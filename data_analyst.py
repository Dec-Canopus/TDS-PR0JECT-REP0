# robust_data_analyst_pro_validating.py
"""
Robust Data Analyst Pro — with LLM Critic/Validator Loop

Key features
------------
1) Modular service class that orchestrates: data loading → codegen → sandbox exec → validation → fix+retry.
2) Dual-LLM option (fast agent for codegen; stronger critic for validation).
3) Hardened sandbox: AST-based static checks + runtime resource limits + import whitelist inside wrapper.
4) Safer JSON/code extraction and retry logic with structured feedback to the agent.
5) Extended DataLoader with recursion limit for archives and support for Excel.

HTTP API
--------
POST /analyze
Form fields:
- query: str (required)
- google_api_key: str (required)
- files: List[UploadFile] (optional)

Returns JSON: { result | error, execution metadata }
"""

import os
import sys
import re
import json
import time
import ast
import hashlib
import logging
import shutil
import zipfile
import tarfile
import tempfile
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

import pandas as pd
import numpy as np
import duckdb
import tabula
import requests
from PIL import Image
import pytesseract

from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv
load_dotenv()


# ==============================
#  CONFIGURATION & LOGGING
# ==============================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("robust_da")

TEMP_DIR = Path(tempfile.mkdtemp(prefix="data_analyst_"))
logger.info(f"📁 Temporary directory: {TEMP_DIR}")


@dataclass
class Config:
    temp_dir: Path = field(default_factory=lambda: TEMP_DIR)
    max_retries: int = 4
    timeout: int = 45
    max_memory_mb: int = 512
    max_cpu_time: int = 20
    work_dir_prefix: str = "exec_"
    recursion_limit: int = 3
    allowed_imports: List[str] = field(default_factory=lambda: [
        "json", "pandas", "numpy"
    ])
    # NOTE: these are *patterns* for quick filtering; AST validator is authoritative
    dangerous_patterns: List[str] = field(default_factory=lambda: [
        r"__import__\s*\(", r"exec\s*\(", r"eval\s*\(", r"compile\s*\(",
        r"globals\s*\(\s*\)", r"locals\s*\(\s*\)", r"open\s*\([^)]*[\"\'][wxa]",
        r"subprocess\.", r"os\.system", r"os\.popen", r"os\.spawn", r"socket\.",
        r"urllib\.request", r"requests\.(post|put|patch|delete)"
    ])
    supported_formats: List[str] = field(default_factory=lambda: [
        ".csv", ".json", ".xlsx", ".xls", ".parquet", ".pdf", ".zip", ".tar", ".gz",
        ".html", ".htm", ".png", ".jpg", ".jpeg"
    ])
    ocr_enabled: bool = True
    agent_model: str = "gemini-2.5-flash"
    critic_model: str = "gemini-2.5-flash"


config = Config()


# ==============================
#  UTILS — CODE/JSON EXTRACTION
# ==============================

def extract_code(text: str) -> str:
    """Extract python code block if present; else return raw text."""
    if not text:
        return ""
    m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    return (m.group(1).strip() if m else text.strip())


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    # First, try direct
    try:
        return json.loads(text)
    except Exception:
        pass
    # Then, largest JSON-like block
    matches = list(re.finditer(r"\{[\s\S]*\}", text))
    for m in reversed(matches):
        try:
            return json.loads(m.group())
        except Exception:
            continue
    return None


# ==============================
#  SECURE SANDBOX EXECUTOR
# ==============================

class SafeAstValidator(ast.NodeVisitor):
    """Rejects imports, attribute access to dangerous names, and banned calls."""
    banned_names = {
        "eval", "exec", "compile", "open", "__import__", "input",
        # os/system/process/network primitives
        "system", "popen", "spawn", "fork", "kill",
        # builtins that can escalate
        "globals", "locals", "vars", "setattr", "getattr",
        # subprocess and requests (mutating)
        "run", "Popen", "call"
    }
    banned_modules = {"os", "sys", "subprocess", "socket", "requests", "urllib"}

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name.split(".")[0] not in config.allowed_imports:
                raise ValueError(f"Import not allowed: {alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.module and node.module.split(".")[0] not in config.allowed_imports:
            raise ValueError(f"ImportFrom not allowed: {node.module}")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        # Disallow attr access on banned modules like os.system
        if isinstance(node.value, ast.Name) and node.value.id in self.banned_modules:
            raise ValueError(f"Use of banned module attribute: {node.value.id}.{node.attr}")
        self.generic_visit(node)

    def visit_Call(self, node):
        # Disallow direct calls to banned names
        if isinstance(node.func, ast.Name) and node.func.id in self.banned_names:
            raise ValueError(f"Call to banned function: {node.func.id}")
        if isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name):
                base = node.func.value.id
                if base in self.banned_modules:
                    raise ValueError(f"Call to banned API: {base}.{node.func.attr}")
        self.generic_visit(node)


class SecureSandbox:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def _validate_code(self, code: str) -> Tuple[bool, str]:
        for pattern in self.cfg.dangerous_patterns:
            if re.search(pattern, code, re.IGNORECASE):
                return False, f"Dangerous pattern detected: {pattern}"
        try:
            tree = ast.parse(code)
            SafeAstValidator().visit(tree)
        except Exception as e:
            return False, f"Unsafe or invalid code: {e}"
        return True, ""

    def _set_resource_limits_code(self) -> str:
        return f"""
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, ({self.cfg.max_memory_mb * 1024 * 1024}, -1))
    resource.setrlimit(resource.RLIMIT_CPU, ({self.cfg.max_cpu_time}, -1))
except Exception:
    pass
"""

    def execute_code(self, code: str, timeout: Optional[int] = None) -> Dict[str, Any]:
        timeout = timeout or self.cfg.timeout
        is_valid, err = self._validate_code(code)
        if not is_valid:
            return {"success": False, "stdout": "", "stderr": err, "json_valid": False, "result": None, "raw_output": ""}

        work_dir = Path(tempfile.mkdtemp(prefix=self.cfg.work_dir_prefix))
        script_path = work_dir / "script.py"

        # Runtime import whitelist shim
        whitelist = ",".join([repr(x) for x in self.cfg.allowed_imports])
        wrapper = f"""
import builtins, sys, json, signal

ALLOWED = [{whitelist}]

# Minimal import policy: allow only whitelisted top-level modules
_real_import = builtins.__import__

def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split('.')[0]
    if root not in ALLOWED:
        raise ImportError(f'Import not allowed: {{name}}')
    return _real_import(name, globals, locals, fromlist, level)

builtins.__import__ = _guarded_import

# Watchdog timeout

def _timeout_handler(signum, frame):
    sys.stderr.write('Execution timed out\n')
    sys.exit(1)

signal.signal(signal.SIGALRM, _timeout_handler)
signal.alarm({timeout})
{self._set_resource_limits_code()}

# ==== USER CODE START ====
try:
{chr(10).join('    ' + ln for ln in code.splitlines())}
except SystemExit:
    raise
except Exception as e:
    import traceback
    sys.stderr.write(f"Error: {{e}}\n")
    traceback.print_exc()
    sys.exit(1)
finally:
    signal.alarm(0)
"""
        script_path.write_text(wrapper, encoding="utf-8")

        try:
            result = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(work_dir)
            )
            stdout, stderr = result.stdout, result.stderr
            success = result.returncode == 0
        except subprocess.TimeoutExpired:
            stdout, stderr, success = "", "Execution timed out", False
        except Exception as e:
            stdout, stderr, success = "", f"Sandbox error: {e}", False

        json_out = extract_json(stdout.strip())
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        except Exception:
            pass

        return {
            "success": success,
            "stdout": stdout,
            "stderr": stderr,
            "json_valid": json_out is not None,
            "result": json_out,
            "raw_output": stdout,
        }


# ==============================
#  DATA LOADER (Extended)
# ==============================

class DataLoader:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def from_url(self, url: str) -> List[str]:
        url_l = url.lower()
        try:
            if url_l.endswith((".parquet", ".csv")):
                return self._duckdb_load(url)
            elif url_l.endswith(".pdf"):
                return self._pdf_load_url(url)
            elif url_l.endswith((".zip", ".tar", ".tar.gz", ".tgz")):
                return self._archive_load_url(url)
            else:
                return self._html_load(url)
        except Exception as e:
            logger.error(f"from_url failed: {e}")
            return []

    def _duckdb_load(self, url: str) -> List[str]:
        try:
            df = duckdb.sql(f"SELECT * FROM '{url}' LIMIT 100").df()
            return [self._save_df(df, "duckdb")]
        except Exception as e:
            logger.error(f"DuckDB failed: {e}")
            return []

    def _pdf_load_url(self, url: str) -> List[str]:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            tmp.write(r.content)
            tmp.flush()
            tmp_path = tmp.name
        try:
            tables = tabula.read_pdf(tmp_path, pages='all', multiple_tables=True)
            return [self._save_df(t, f"pdf_table_{i}") for i, t in enumerate(tables) if hasattr(t, 'empty') and not t.empty]
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    def _html_load(self, url: str) -> List[str]:
        dfs = pd.read_html(url)
        return [self._save_df(df, f"html_table_{i}") for i, df in enumerate(dfs) if not df.empty]

    def from_file(self, path: str, depth: int = 0) -> List[str]:
        p = Path(path)
        ext = p.suffix.lower()
        try:
            if ext in [".png", ".jpg", ".jpeg"] and config.ocr_enabled:
                text = pytesseract.image_to_string(Image.open(p))
                df = pd.DataFrame([{"ocr_text": text}])
                return [self._save_df(df, "ocr")]
            elif ext in [".zip", ".tar", ".gz"]:
                return self._archive_load_file(path, depth)
            elif ext == ".pdf":
                tables = tabula.read_pdf(str(p), pages='all', multiple_tables=True)
                return [self._save_df(t, f"pdf_table_{i}") for i, t in enumerate(tables) if hasattr(t, 'empty') and not t.empty]
            elif ext in [".xls", ".xlsx"]:
                df = pd.read_excel(p)
                return [self._save_df(df, "loaded_excel")]
            elif ext == ".csv":
                df = pd.read_csv(p)
                return [self._save_df(df, "loaded_csv")]
            elif ext == ".json":
                df = pd.read_json(p)
                return [self._save_df(df, "loaded_json")]
            elif ext == ".parquet":
                df = pd.read_parquet(p)
                return [self._save_df(df, "loaded_parquet")]
            else:
                return []
        except Exception as e:
            logger.error(f"from_file failed on {path}: {e}")
            return []

    def _archive_load_file(self, path: str, depth: int) -> List[str]:
        if depth >= self.cfg.recursion_limit:
            return []
        extracted = []
        with tempfile.TemporaryDirectory() as tmpdir:
            if path.endswith('.zip'):
                with zipfile.ZipFile(path, 'r') as z:
                    z.extractall(tmpdir)
            else:
                with tarfile.open(path, 'r:*') as t:
                    t.extractall(tmpdir)
            for f in Path(tmpdir).rglob("*.*"):
                extracted += self.from_file(str(f), depth + 1)
        return extracted

    def _archive_load_url(self, url: str) -> List[str]:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            tmp.write(r.content)
            tmp.flush()
            tmp_path = tmp.name
        try:
            return self._archive_load_file(tmp_path, 0)
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    def _save_df(self, df: pd.DataFrame, prefix: str) -> str:
        h = hashlib.sha256(f"{df.shape}{list(df.columns)}".encode()).hexdigest()[:8]
        out = config.temp_dir / f"{prefix}_{h}.pkl"
        df.to_pickle(out)
        return str(out)


# ==============================
#  LLM ORCHESTRATION (Agent + Critic)
# ==============================

CODE_BASIS_PROMPT = """
You are a secure Python coder. Write minimal, correct code that:
1) Imports ONLY: json, pandas as pd, numpy as np
2) Loads dataframes from provided pickle paths using pd.read_pickle(path)
3) Performs the requested analysis
4) Produces a single JSON object in variable RESULT_JSON
5) Ends with: print(json.dumps(RESULT_JSON))
Constraints:
- Do NOT write files, spawn processes, or import any library beyond json/pandas/numpy.
- Be explicit about which provided path you load.
- Keep outputs concise and structured.
""".strip()

VALIDATOR_PROMPT_TMPL = """
You are a meticulous data analysis reviewer. Your job is to determine if the output correctly and fully addresses the original user query.

### Original Task:
{query}

### Executed Code:
```python
{code}
```

Execution Output (JSON as string):
{output}

Available Data Context (truncated):
{context_excerpt}

Instructions:
Carefully compare the output against the task.
Check for:
- Correctness of calculations (e.g., correct column used, right aggregation)
- Completeness (does it answer all parts of the question?)
- Relevance (is the output meaningful and on-topic?)
- Data alignment (are the values plausible given the dataset?)
Respond ONLY with a JSON object:
{{
  "is_valid": true|false,
  "confidence": "high|medium|low",
  "feedback": "Brief explanation of why it's valid or what's missing/wrong"
}}
Do NOT add any other text.
""".strip()


class RobustDataAnalystService:
    def __init__(self, cfg: Config, google_api_key: str):
        self.cfg = cfg
        self.agent_llm = ChatGoogleGenerativeAI(model=cfg.agent_model, temperature=0.0, api_key=google_api_key)
        self.critic_llm = ChatGoogleGenerativeAI(model=cfg.critic_model, temperature=0.0, api_key=google_api_key)
        self.sandbox = SecureSandbox(cfg)
        self.loader = DataLoader(cfg)

    # ---------- Context builders ----------
    def build_context(self) -> Dict[str, Any]:
        pkls = list(self.cfg.temp_dir.glob("*.pkl"))
        return {
            "available_data": [str(p) for p in pkls],
            "summaries": {str(p): pd.read_pickle(p).head(8).to_string() for p in pkls}
        }

    # ---------- Code generation ----------
    def gen_code(self, query: str, context: Dict[str, Any], previous_code: str = "", error: str = "", attempt: int = 0) -> str:
        system = CODE_BASIS_PROMPT
        user = (
            f"Task: {query}\n" \
            f"Context paths: {json.dumps(context.get('available_data', []), indent=2)}\n" \
            f"Context sample heads: {json.dumps(context.get('summaries', {}), indent=2)}\n" \
            + (f"\nPrevious code (attempt {attempt}):\n```python\n{previous_code}\n```\n" if previous_code else "") \
            + (f"\nObserved error to fix:\n{error}\n" if error else "")
        )
        resp = self.agent_llm.invoke(system + "\n\n" + user)
        return extract_code(resp.content)

    # ---------- Execution ----------
    def execute(self, code: str) -> Dict[str, Any]:
        return self.sandbox.execute_code(code, timeout=self.cfg.timeout)

    # ---------- Validation ----------
    def validate_output(self, query: str, code: str, output_json: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        context_excerpt = json.dumps({k: (str(v)[:500] if not isinstance(v, dict) else {kk: str(vv)[:300] for kk, vv in v.items()}) for k, v in context.items()}, indent=2)
        prompt = VALIDATOR_PROMPT_TMPL.format(
            query=query,
            code=code,
            output=json.dumps(output_json, indent=2, default=str),
            context_excerpt=context_excerpt,
        )
        try:
            resp = self.critic_llm.invoke(prompt)
            verdict = extract_json(resp.content)
            if not isinstance(verdict, dict):
                raise ValueError("Validator returned non-JSON or empty response")
            # Normalize fields
            verdict["is_valid"] = bool(verdict.get("is_valid", False))
            verdict["confidence"] = str(verdict.get("confidence", "low")).lower()
            verdict["feedback"] = str(verdict.get("feedback", "No feedback"))
            return verdict
        except Exception as e:
            return {"is_valid": False, "confidence": "low", "feedback": f"Validation error: {e}"}

    # ---------- Solve loop ----------
    def solve(self, query: str) -> Dict[str, Any]:
        context = self.build_context()
        attempt = 0
        code = ""
        last_error = ""
        output_data: Optional[Dict[str, Any]] = None

        while attempt <= self.cfg.max_retries:
            logger.info(f"Attempt {attempt + 1}/{self.cfg.max_retries + 1}")
            code = self.gen_code(query, context, previous_code=code if attempt > 0 else "", error=last_error, attempt=attempt)
            exec_result = self.execute(code)

            if not exec_result["success"]:
                last_error = exec_result.get("stderr") or "Unknown execution failure"
                attempt += 1
                continue

            if not exec_result["json_valid"]:
                last_error = f"Invalid JSON output: {exec_result.get('raw_output', '')[:300]}"
                attempt += 1
                continue

            output_data = exec_result["result"]
            val = self.validate_output(query, code, output_data, context)
            if val.get("is_valid"):
                return {
                    "result": output_data,
                    "code": code,
                    "attempts": attempt + 1,
                    "validated": True,
                    "validator_confidence": val.get("confidence", "low"),
                    "validator_feedback": val.get("feedback", "")
                }
            else:
                last_error = f"Output rejected by validator: {val.get('feedback')} (confidence: {val.get('confidence')})"
                attempt += 1

        # Fallback if all attempts failed
        return self._fallback_response(query, context, last_error)

    def _fallback_response(self, query: str, context: Dict[str, Any], error: str) -> Dict[str, Any]:
        # Lightweight, honest fallback
        return {
            "error": "Unable to produce a validated answer after retries.",
            "last_error": error,
            "available_data": context.get("available_data", []),
            "validated": False
        }


# ==============================
#  FASTAPI SERVER
# ==============================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- STARTUP (optional) ---
    logger.info("🚀 Robust Data Analyst Pro starting...")
    yield
    # --- SHUTDOWN ---
    try:
        shutil.rmtree(config.temp_dir, ignore_errors=True)
        logger.info("🧹 Cleaned up temp files.")
    except Exception as e:
        logger.warning(f"Cleanup failed: {e}")

app = FastAPI(
    title="Robust Data Analyst Pro (with Validator)",
    version="3.0",
    lifespan=lifespan
)

@app.post("/analyze")
async def analyze(
    files: List[UploadFile] = File(...),  # Required, must include question.txt/questions.txt
):
    start = time.time()
    service = RobustDataAnalystService(config, google_api_key=os.environ.get("GOOGLE_API_KEY"))

    question_text = None
    data_paths: List[str] = []

    for file in files:
        dest = config.temp_dir / file.filename
        with open(dest, "wb") as f:
            f.write(await file.read())

        filename_lower = file.filename.lower()
        if filename_lower in ("question.txt", "questions.txt"):
            try:
                text_content = dest.read_text(encoding="utf-8", errors="ignore").strip()
                if text_content:
                    question_text = text_content
            except Exception as e:
                logger.error(f"Failed to read question file {dest}: {e}")
        else:
            # Process as data file
            data_paths.extend(service.loader.from_file(str(dest)))

    # Ensure we have a valid question
    if not question_text:
        return JSONResponse({
            "error": "No question.txt or questions.txt file found with valid content.",
            "status": "failed"
        }, status_code=400)

    query = question_text.strip()

    # Run the solver
    try:
        solution = service.solve(query)
        duration = time.time() - start
        if solution.get("validated"):
            return JSONResponse({
                "result": solution["result"],
                "execution_time": duration,
                "attempts": solution["attempts"],
                "validated": True,
                "validator_confidence": solution.get("validator_confidence"),
                "validator_feedback": solution.get("validator_feedback"),
            })
        else:
            return JSONResponse({
                **solution,
                "execution_time": duration,
                "status": "failed"
            }, status_code=500)
    except Exception as e:
        return JSONResponse({
            "error": f"Server exception: {e}",
            "status": "failed"
        }, status_code=500)

# UPLOAD_DIR = Path("uploads")
# UPLOAD_DIR.mkdir(exist_ok=True)

# @app.post("/api/")
# async def upload_files(
#     questions: UploadFile = File(..., description="The required questions.txt file"),
#     other_files: Optional[List[UploadFile]] = File(None, description="Optional additional files")
# ):
#     # --- Validate questions.txt ---
#     if questions.filename.lower() != "questions.txt":
#         raise HTTPException(status_code=400, detail="The required file must be named 'questions.txt'")

#     saved_files = []

#     # Save questions.txt
#     q_path = UPLOAD_DIR / questions.filename
#     with open(q_path, "wb") as buffer:
#         shutil.copyfileobj(questions.file, buffer)
#     saved_files.append(str(q_path))

#     # Save and process other files
#     if other_files:
#         for file in other_files:
#             file_path = UPLOAD_DIR / file.filename
#             with open(file_path, "wb") as buffer:
#                 shutil.copyfileobj(file.file, buffer)
#             saved_files.append(str(file_path))

#             # If it's a ZIP file, extract it
#             if file.filename.lower().endswith(".zip"):
#                 extract_dir = UPLOAD_DIR / f"{file.filename}_extracted"
#                 extract_dir.mkdir(exist_ok=True)
#                 with zipfile.ZipFile(file_path, "r") as zip_ref:
#                     zip_ref.extractall(extract_dir)
#                 saved_files.append(f"Extracted to: {extract_dir}")

#     return {
#         "message": "Files uploaded successfully",
#         "processed_files": saved_files
#     }