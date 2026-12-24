"""Single entry point for every LLM call: Ollama, temperature 0, JSON-schema-constrained output,
Pydantic validation, and a runtime log row (time, tokens, GPU memory) per call."""
import csv
import json
import subprocess
import time
from datetime import datetime

import ollama
from pydantic import BaseModel, ValidationError

from src.config import LLM_MODEL, REPORTS

RUNTIME_CSV = REPORTS / "runtime.csv"
_FIELDS = ["timestamp", "case_id", "agent", "model", "seconds", "prompt_tokens", "output_tokens",
           "gpu_mem_mb", "ok"]


def _gpu_mem_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return ""


def _log(row: dict):
    new = not RUNTIME_CSV.exists()
    with open(RUNTIME_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def chat_json(system: str, user: str, schema: type[BaseModel], *, case_id="", agent="",
              max_tokens=256, log_gpu=False):
    """Returns (parsed_model_or_None, raw_text, info)."""
    t0 = time.time()
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        format=schema.model_json_schema(),
        options={"temperature": 0, "num_predict": max_tokens, "seed": 42, "num_ctx": 4096},
    )
    dt = time.time() - t0
    raw = resp["message"]["content"]
    parsed, ok = None, False
    try:
        parsed = schema.model_validate(json.loads(raw))
        ok = True
    except (json.JSONDecodeError, ValidationError):
        pass
    info = {"seconds": round(dt, 3), "prompt_tokens": resp.get("prompt_eval_count", 0) or 0,
            "output_tokens": resp.get("eval_count", 0) or 0}
    _log({"timestamp": datetime.now().isoformat(timespec="seconds"), "case_id": case_id, "agent": agent,
          "model": LLM_MODEL, **info, "gpu_mem_mb": _gpu_mem_mb() if log_gpu else "", "ok": ok})
    return parsed, raw, info


def chat_text(system: str, user: str, *, case_id="", agent="", max_tokens=200):
    t0 = time.time()
    resp = ollama.chat(model=LLM_MODEL,
                       messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                       options={"temperature": 0, "num_predict": max_tokens, "seed": 42, "num_ctx": 4096})
    dt = time.time() - t0
    info = {"seconds": round(dt, 3), "prompt_tokens": resp.get("prompt_eval_count", 0) or 0,
            "output_tokens": resp.get("eval_count", 0) or 0}
    _log({"timestamp": datetime.now().isoformat(timespec="seconds"), "case_id": case_id, "agent": agent,
          "model": LLM_MODEL, **info, "gpu_mem_mb": "", "ok": True})
    return resp["message"]["content"].strip(), info
