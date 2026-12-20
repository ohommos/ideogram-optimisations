"""CPU check for snapshot_trim (no GPU): python test_snapshot_trim.py

Compiles a small model with torch.compile (Inductor, CPU), then checks that
shutdown_compile_helpers() leaves no helper processes, the compiled model still gives the same
output, and a later recompile (new shape) works in-process without starting a new pool.
Needs torch and a C++ compiler (Inductor's CPU backend).
"""

from __future__ import annotations

import json
import time

import torch

import snapshot_trim


def main() -> None:
  torch.manual_seed(0)
  model = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.GELU(), torch.nn.Linear(512, 256))
  compiled = torch.compile(model, dynamic=False)
  x = torch.randn(8, 256)
  with torch.no_grad():
    first = compiled(x)
  time.sleep(2)  # the pool can finish starting in the background

  before = snapshot_trim.memory_report()
  trim = snapshot_trim.shutdown_compile_helpers()
  after = snapshot_trim.memory_report()
  print("before:", json.dumps({k: v for k, v in before.items() if k != "helpers"}))
  print("helpers before:", json.dumps(before["helpers"][:5]))
  print("trim:", json.dumps(trim))
  print("after:", json.dumps({k: v for k, v in after.items() if k != "helpers"}))

  with torch.no_grad():
    again = compiled(x)
    small = torch.randn(3, 256)
    other = compiled(small)  # new static shape: forces a recompile, in-process now
    eager = model(small)
  assert torch.equal(first, again), "compiled output changed after closing the helpers"
  assert torch.allclose(other, eager, atol=1e-5), "recompiled output differs from eager"
  helpers_now = len(snapshot_trim.descendants())

  checks = {
    "helpers_before": trim["helpers_before"],
    "helpers_after": trim["helpers_after"],
    "helpers_after_recompile": helpers_now,
    "output_identical": True,
    "helper_anon_gb_freed": round(before["helpers_anon_gb"] - after["helpers_anon_gb"], 2),
    "helper_rss_gb_freed": round(before["helpers_rss_gb"] - after["helpers_rss_gb"], 2),
  }
  print("checks:", json.dumps(checks))
  assert trim["helpers_after"] == 0, f"helpers left: {trim['leftover']}"
  assert helpers_now == 0, "a recompile started new helper processes"
  if trim["helpers_before"] == 0:
    print("NOTE: no helper pool was running on CPU, so the shutdown itself was not exercised here")
  print("OK")


if __name__ == "__main__":
  main()
