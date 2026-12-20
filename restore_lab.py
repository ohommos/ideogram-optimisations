"""Stage 10: close torch.compile's helper processes before the GPU snapshot, and measure it.

A separate Modal app (ideogram46-restore-lab), so the live app and its snapshots are untouched.
One class, Bf16OptLean: exactly the live Bf16Opt (bf16, mask-free attention, per-block
compile, warm-up at 1024 / 2048 / 2K edit), same GPU type, plus two things just before the
snapshot:

  1. memory_report() before and after, so the snapshot-size change is measured directly
     (anonymous host memory of every process + GPU memory in use);
  2. snapshot_trim.shutdown_compile_helpers(): closes Inductor's compile pool.

Benchmark (from this folder, on a machine with the Modal CLI):

  modal deploy restore_lab.py
  modal run restore_lab.py::bench --target lab  --builds 4 --calls 5
  modal run restore_lab.py::bench --target live --calls 5

`--target lab` first makes cold calls until one comes back restored from a snapshot (Modal
builds 2-3 snapshots per GPU type), then makes `calls` measured cold restores. Every lab call
asks its container to stop right after answering, so the next call is cold again. The live
Bf16Opt (app ideogram46-test) is the baseline: same code minus the trim; its idle window is
2 s, so bench waits `gap` seconds between calls. Same prompt and seed everywhere, so the
image hashes show whether outputs are identical. Results go to results/stage-10/.
"""

from __future__ import annotations

import os

import modal

APP_NAME = "ideogram46-restore-lab"
LIVE_APP = "ideogram46-test"
IDEOGRAM_COMMIT = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
WEIGHTS_ROOT = "/weights"
HERE = os.path.dirname(os.path.abspath(__file__))
GPU = "H100"  # same as the live Bf16Opt, so the only difference is the trim

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("ideogram46-weights")

image = (  # identical to modal_app.turbo_image, plus snapshot_trim.py
  modal.Image.debian_slim(python_version="3.12")
  .apt_install("git", "libgl1", "libglib2.0-0")
  .pip_install("torch>=2.11", "torchvision")
  .pip_install(f"git+https://github.com/ideogram-oss/ideogram4.6@{IDEOGRAM_COMMIT}")
  .pip_install("fastapi[standard]")
  .apt_install("build-essential")
)
for _name in ("engine.py", "turbo_opt.py", "snapshot_trim.py"):
  image = image.add_local_file(os.path.join(HERE, _name), f"/root/{_name}")

PROMPT = "a street poster that says HELLO SITRA in bold red letters, photo"
SEED = 11


@app.cls(
  image=image,
  gpu=GPU,
  volumes={WEIGHTS_ROOT: weights},
  timeout=900,
  scaledown_window=2,
  max_containers=1,
  enable_memory_snapshot=True,
  experimental_options={"enable_gpu_snapshot": True},
)
class Bf16OptLean:
  @modal.enter(snap=True)
  def load(self) -> None:
    import time

    import torch

    import snapshot_trim
    import turbo_opt
    from engine import Engine, warm_up

    self.engine = Engine(f"{WEIGHTS_ROOT}/bf16", "h100-bf16-opt-lean")
    report = {"weights_load_seconds": self.engine.load_seconds}
    report.update(turbo_opt.optimize(self.engine.pipe, lora_path=None))
    started = time.time()
    warm_up(self.engine)
    report["compile_and_warmup_seconds"] = round(time.time() - started, 1)
    result = self.engine.run({"prompt": "a lighthouse on a cliff at sunset, photo", "width": 2048,
                              "height": 2048, "steps": 12, "seed": 11})
    report["optimized_2k_12step_seconds"] = result.get("inference_seconds")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    report["memory_before_trim"] = snapshot_trim.memory_report()
    report["trim"] = snapshot_trim.shutdown_compile_helpers()
    report["memory_after_trim"] = snapshot_trim.memory_report()
    self.engine.served = 0
    self.engine.build_report = report
    self.built_unix = time.time()
    print("build report:", report)

  @modal.enter(snap=False)
  def restored(self) -> None:
    import time

    import snapshot_trim

    now = time.time()
    self.engine.container_ready_unix = now
    # snap=False runs right after snap=True when a snapshot is being built, and much later
    # (in a new container) after a restore.
    # Taking the snapshot itself can take over 20 s, so use a wide margin.
    self.from_snapshot = now - self.built_unix > 300
    self.memory_at_ready = snapshot_trim.memory_report()

  @modal.method()
  def run(self, req: dict) -> dict:
    import snapshot_trim

    stop = bool(req.pop("shutdown_after", False))
    result = self.engine.run(req)
    result["from_snapshot"] = self.from_snapshot
    result["memory_at_ready"] = self.memory_at_ready
    result["helpers_after_request"] = len(snapshot_trim.descendants())
    if stop:
      import modal.experimental

      modal.experimental.stop_fetching_inputs()
      result["container_stopping"] = True
    return result


def _one_call(cls, lab: bool) -> dict:
  import hashlib
  import time

  req = {"prompt": PROMPT, "width": 2048, "height": 2048, "seed": SEED}
  if lab:
    req["shutdown_after"] = True
  started = time.time()
  result = cls().run.remote(req)
  total = time.time() - started
  images = result.pop("images", None) or [""]
  ready = result.get("container_ready_unix") or 0
  begun = result.get("request_start_unix") or 0
  return {
    "end_to_end": round(total, 1),
    "until_container_ready": round(ready - started, 1),
    "ready_to_request": round(begun - ready, 1),
    "inference": result.get("inference_seconds"),
    "gpu": result.get("gpu"),
    "from_snapshot": result.get("from_snapshot"),
    "helpers_at_ready": (result.get("memory_at_ready") or {}).get("helper_count"),
    "helpers_after_request": result.get("helpers_after_request"),
    "image_sha256": hashlib.sha256(images[0].encode()).hexdigest()[:16],
    "error": result.get("error"),
    "build_report": result.get("build_report"),
    "memory_at_ready": result.get("memory_at_ready"),
  }


@app.local_entrypoint()
def bench(target: str = "lab", builds: int = 4, calls: int = 5, gap: int = 20,
          out_dir: str = "results/stage-10") -> None:
  import json
  import pathlib
  import time

  lab = target == "lab"
  cls = modal.Cls.from_name(APP_NAME if lab else LIVE_APP, "Bf16OptLean" if lab else "Bf16Opt")
  folder = pathlib.Path(out_dir)
  folder.mkdir(parents=True, exist_ok=True)
  rows = []

  def call(kind: str) -> dict:
    row = {"kind": kind, **_one_call(cls, lab)}
    rows.append(row)
    brief = {k: v for k, v in row.items() if k not in ("build_report", "memory_at_ready")}
    print(json.dumps(brief))
    if row.get("build_report"):
      report = row["build_report"]
      for key in ("memory_before_trim", "trim", "memory_after_trim"):
        if key in report:
          print(key, json.dumps(report[key]))
    (folder / f"bench-{target}.json").write_text(json.dumps(rows, indent=2))
    time.sleep(gap)  # let the container stop before the next call
    return row

  if lab:
    for _ in range(builds):  # snapshot-building cold starts, until one restores
      if call("build").get("from_snapshot"):
        break
  for _ in range(calls):
    call("measured")
  measured = [r for r in rows if r["kind"] == "measured" and not r.get("error")]
  if measured:
    ready = sorted(r["until_container_ready"] for r in measured)
    total = sorted(r["end_to_end"] for r in measured)
    summary = {"target": target, "calls": len(measured),
               "until_ready_median": ready[len(ready) // 2], "until_ready_min": ready[0],
               "until_ready_max": ready[-1], "end_to_end_median": total[len(total) // 2],
               "image_hashes": sorted({r["image_sha256"] for r in measured}),
               "gpus": sorted({str(r["gpu"]) for r in measured})}
    print("summary", json.dumps(summary))
    (folder / f"summary-{target}.json").write_text(json.dumps(summary, indent=2))
