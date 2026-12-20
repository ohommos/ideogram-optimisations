"""Shrink what a Modal GPU memory snapshot has to capture: close torch.compile's helpers.

torch.compile (Inductor) compiles kernels in a pool of helper processes. The pool stays alive
after compiling, and a Modal memory snapshot captures every process in the container, so
those helpers' memory is written into the snapshot and read back on every restore.

shutdown_compile_helpers() closes the pool just before the snapshot and switches Inductor to
in-process compiling, so a later recompile (rare: new shapes are covered by dynamic shapes
and the warm-up) runs in the main process instead of starting a new pool after a restore.
Model weights, compiled kernels and outputs are untouched.

memory_report() describes the container at that moment: every process with its resident
and anonymous (non-file) memory, plus GPU memory in use. Anonymous host memory plus GPU
memory in use is the best proxy we have for snapshot size (Modal does not report it).
"""

from __future__ import annotations

import os
import time
from typing import Any


def _read(path: str) -> str:
  try:
    with open(path) as handle:
      return handle.read()
  except OSError:
    return ""


def _status_kb(status: str, field: str) -> int:
  for line in status.splitlines():
    if line.startswith(field + ":"):
      parts = line.split()
      if len(parts) >= 2 and parts[1].isdigit():
        return int(parts[1])
  return 0


def processes() -> list[dict[str, Any]]:
  """Every process visible in /proc: pid, parent, short command line, memory in MB."""
  found = []
  for name in os.listdir("/proc"):
    if not name.isdigit():
      continue
    status = _read(f"/proc/{name}/status")
    if not status:
      continue
    cmdline = _read(f"/proc/{name}/cmdline").replace("\x00", " ").strip()
    found.append({
      "pid": int(name),
      "ppid": _status_kb(status, "PPid"),
      "cmd": cmdline[:160],
      "rss_mb": round(_status_kb(status, "VmRSS") / 1024, 1),
      "anon_mb": round(_status_kb(status, "RssAnon") / 1024, 1),
    })
  return found


def descendants(pid: int | None = None, table: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
  """All processes below `pid` (default: this process), children of children included."""
  pid = os.getpid() if pid is None else pid
  table = processes() if table is None else table
  children: dict[int, list[dict[str, Any]]] = {}
  for proc in table:
    children.setdefault(proc["ppid"], []).append(proc)
  out, todo = [], [pid]
  while todo:
    for child in children.get(todo.pop(), []):
      out.append(child)
      todo.append(child["pid"])
  return out


def _gpu_report() -> dict[str, Any]:
  try:
    import torch

    if not torch.cuda.is_available():
      return {}
    free, total = torch.cuda.mem_get_info()
    return {
      "gpu_used_gb": round((total - free) / 1e9, 2),
      "torch_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
      "torch_reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
    }
  except Exception as error:  # noqa: BLE001
    return {"gpu_error": f"{type(error).__name__}: {error}"}


def memory_report() -> dict[str, Any]:
  table = processes()
  helpers = descendants(table=table)
  me = next((p for p in table if p["pid"] == os.getpid()), {})
  report: dict[str, Any] = {
    "process_count": len(table),
    "helper_count": len(helpers),
    "main_rss_gb": round(me.get("rss_mb", 0) / 1024, 2),
    "main_anon_gb": round(me.get("anon_mb", 0) / 1024, 2),
    "helpers_rss_gb": round(sum(p["rss_mb"] for p in helpers) / 1024, 2),
    "helpers_anon_gb": round(sum(p["anon_mb"] for p in helpers) / 1024, 2),
    "all_anon_gb": round(sum(p["anon_mb"] for p in table) / 1024, 2),
    "helpers": [{k: p[k] for k in ("pid", "cmd", "rss_mb", "anon_mb")} for p in helpers[:40]],
  }
  for path in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
    value = _read(path).strip()
    if value.isdigit():
      report["cgroup_memory_gb"] = round(int(value) / 1e9, 2)
      break
  report.update(_gpu_report())
  if "gpu_used_gb" in report:
    # Modal's sandbox reports RssAnon as 0, so prefer the container's total memory there.
    host = report.get("cgroup_memory_gb") or report["all_anon_gb"]
    report["snapshot_proxy_gb"] = round(host + report["gpu_used_gb"], 2)
  return report


def shutdown_compile_helpers(wait_seconds: float = 15.0) -> dict[str, Any]:
  """Close Inductor's compile pool and make later compiles run in this process."""
  before = descendants()
  result: dict[str, Any] = {"helpers_before": len(before)}
  try:
    from torch._inductor import async_compile

    async_compile.shutdown_compile_workers()
    result["shutdown_call"] = "torch._inductor.async_compile.shutdown_compile_workers"
  except Exception as error:  # noqa: BLE001
    result["shutdown_error"] = f"{type(error).__name__}: {error}"
  try:
    import torch._inductor.config as inductor_config

    inductor_config.compile_threads = 1
    result["compile_threads"] = 1
  except Exception as error:  # noqa: BLE001
    result["config_error"] = f"{type(error).__name__}: {error}"
  os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"

  deadline = time.time() + wait_seconds
  left = descendants()
  while left and time.time() < deadline:
    _reap()
    time.sleep(0.2)
    left = descendants()
  result["helpers_after"] = len(left)
  result["leftover"] = [{k: p[k] for k in ("pid", "cmd", "rss_mb")} for p in left[:20]]
  result["wait_seconds"] = round(wait_seconds - max(0.0, deadline - time.time()), 1)
  return result


def _reap() -> None:
  """Collect exited children so they don't linger as zombies in the snapshot."""
  while True:
    try:
      pid, _ = os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
      return
    if pid == 0:
      return
