"""Tester page for the Ideogram 4.6 Dev endpoints, hosted on the VPS (not on Modal).

The browser talks only to this server. This server checks the tester password, then calls
the Modal GPU endpoints with the shared API token, which never reaches the browser.

Config: a .env file next to this script (chmod 600), with
  TESTER_KEY=[password testers type into the page]
  API_TOKEN=[same value as the Modal secret ideogram-api]
  URL_H100_BF16=https://...-bf16-generate.modal.run
  URL_H100_FP8=...
  URL_H100_NF4=...
  URL_H100_INT8=...
Run:  uvicorn tester_server:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import hmac
import os
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse

HERE = Path(__file__).resolve().parent


def _load_env(path: Path) -> None:
  if not path.exists():
    return
  for line in path.read_text().splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
      key, value = line.split("=", 1)
      os.environ.setdefault(key.strip(), value.strip())


_load_env(HERE / ".env")

TARGETS = {
  "h100-bf16": ("URL_H100_BF16", "bf16, full precision (reference)"),
  "h100-fp8": ("URL_H100_FP8", "fp8, weight-only (Ideogram code)"),
  "h100-int8": ("URL_H100_INT8", "int8 (ComfyUI)"),
  "h100-nf4": ("URL_H100_NF4", "nf4, 4-bit (Ideogram code)"),
  "h100-bf16-opt": ("URL_H100_BF16_OPT", "bf16, 12 steps, optimised (fast attention + compiled)"),
}

app = FastAPI(title="Ideogram 4.6 Dev tester", docs_url=None, redoc_url=None, openapi_url=None)

# Side-by-side result pages from `modal run modal_app.py::run_compare` (no secrets in them).
_COMPARE = HERE / "results" / "compare"
if _COMPARE.is_dir():
  from fastapi.staticfiles import StaticFiles

  app.mount("/compare", StaticFiles(directory=_COMPARE, html=True), name="compare")
page = (HERE / "tester.html").read_text()
client = httpx.AsyncClient(timeout=httpx.Timeout(900.0, connect=30.0), follow_redirects=True)


def _check_key(key: str | None) -> None:
  if not key or not hmac.compare_digest(key, os.environ["TESTER_KEY"]):
    raise HTTPException(status_code=401, detail="wrong or missing x-api-key")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
  return page


@app.get("/api/targets")
def targets() -> dict:
  return {name: label for name, (env, label) in TARGETS.items() if os.environ.get(env)}


@app.post("/api/generate")
async def generate(req: dict, x_api_key: str | None = Header(default=None)) -> dict:
  _check_key(x_api_key)
  target = req.pop("target", "h100-bf16")
  if target not in TARGETS or not os.environ.get(TARGETS[target][0]):
    raise HTTPException(status_code=400, detail=f"unknown target {target}")
  req["token"] = os.environ["API_TOKEN"]
  started = time.time()
  try:
    response = await client.post(os.environ[TARGETS[target][0]], json=req)
    result = response.json() if response.headers.get("content-type", "").startswith("application/json") \
      else {"error": f"HTTP {response.status_code}: {response.text[:300]}"}
  except Exception as error:  # noqa: BLE001
    result = {"error": f"{type(error).__name__}: {error}"}
  result.setdefault("endpoint", target)
  result["round_trip_seconds"] = round(time.time() - started, 2)
  return result
