"""GPU comparison: the final Final12 stack (12 steps, no LoRA, encoder in the same container) on
L40S, A100 80GB, B200 and H100, each with torch.compile and GPU memory snapshots.

Separate app (ideogram46-gpubench), so the live ideogram46-final endpoints and their snapshots
are untouched. No web endpoints: the benchmark calls the classes directly.

Same stack as final_app.build (stages 5-10), except the attention kernel. FlashAttention 3 is
Hopper-only, so on H100 the FA3 kernel is used exactly as in final_app; on the other GPUs the
fastest correct kernel is timed and picked (PyTorch SDPA, its flash kernel, cuDNN, and FA4 where
PyTorch offers it on Blackwell).

Per GPU, in parallel across GPUs:
  1. first cold call (builds the snapshot), then N cold calls after the container has stopped,
     each one 2K edit, timed end to end from this machine. A call counts as restored from the
     snapshot when the engine was built before the call was sent.
  2. one warm call: all 20 photos in turn, then a batch sweep on the first photo (BATCH_PLAN,
     stops at the first out-of-memory).

  modal deploy gpu_bench_app.py
  modal run gpu_bench_app.py::compare --gpus L40S,A100,B200,H100 --colds 3
"""

from __future__ import annotations

import os

import modal

APP_NAME = "ideogram46-gpubench"
IDEOGRAM_COMMIT = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
FA3_REPO = "kernels-community/flash-attn3"
WEIGHTS_ROOT = "/weights"
HERE = os.path.dirname(os.path.abspath(__file__))
# Batch sweep per GPU, until memory runs out. On H100 batch 4 peaked at 71.3 GB (~9.4 GB per
# extra 2K image on top of ~35 GB), so 80 GB cards stop at 4-5 and a B200 (~180 GB) near 15.
BATCH_PLAN = {
  "L40S": [1, 2],
  "A100": [1, 2, 3, 4, 5],
  "H100": [1, 2, 3, 4, 5],
  "B200": [1, 2, 4, 6, 8, 10, 12, 14, 16, 18],
}
# Modal list prices, GPU only, USD per second (modal.com/pricing, Dec 2026)
PRICE_PER_SECOND = {"L40S": 0.000553, "A100": 0.000747, "H100": 0.001192, "B200": 0.002081}

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("ideogram46-weights")

image = (
  modal.Image.debian_slim(python_version="3.12")
  .apt_install("git", "libgl1", "libglib2.0-0", "build-essential")
  .pip_install("torch>=2.11", "torchvision")
  .pip_install(f"git+https://github.com/ideogram-oss/ideogram4.6@{IDEOGRAM_COMMIT}")
  .pip_install("kernels", "fastapi[standard]")
)
for _name in ("engine.py", "turbo_opt.py", "small_wins.py", "text_trim.py", "fast_snapback.py",
              "snapshot_trim.py"):
  image = image.add_local_file(os.path.join(HERE, _name), f"/root/{_name}")


def _settings(gpu: str) -> dict:
  return dict(
    image=image,
    gpu=gpu,
    volumes={WEIGHTS_ROOT: weights},
    timeout=1800,
    scaledown_window=2,
    max_containers=1,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
  )


def _install_fa3() -> None:
  from kernels import get_kernel

  import turbo_opt

  fa3 = get_kernel(FA3_REPO, version=1)
  stock = turbo_opt._attend

  def attend(q, k, v):  # noqa: ANN001, ANN202  (B, H, L, D) like SDPA
    if turbo_opt.BACKEND != "fa3":
      return stock(q, k, v)
    out = fa3.flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    out = out[0] if isinstance(out, (tuple, list)) else out
    return out.transpose(1, 2)

  turbo_opt._attend = attend


def _try_fa4(report: dict) -> None:
  """Blackwell: time PyTorch's FA4 flash kernel against the kernel already picked."""
  import torch
  import torch.nn.functional as F

  import turbo_opt

  activate = getattr(torch.nn.attention, "activate_flash_attention_impl", None)
  restore = getattr(torch.nn.attention, "restore_flash_attention_impl", None)
  if activate is None:
    report["fa4"] = "not offered by this PyTorch"
    return
  shape = (1, 18, 16640, 256)
  q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
  reference = F.scaled_dot_product_attention(q, k, v)

  def timed() -> float:
    for _ in range(2):
      turbo_opt._attend(q, k, v)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(5):
      turbo_opt._attend(q, k, v)
    end.record()
    torch.cuda.synchronize()
    return round(start.elapsed_time(end) / 5, 2)

  before = turbo_opt.BACKEND
  current = timed()
  try:
    activate("FA4")
    turbo_opt.BACKEND = "flash"
    error = (turbo_opt._attend(q, k, v).float() - reference.float()).abs().max().item()
    fa4 = timed() if error <= 3e-2 else None
    report["fa4"] = {"ms": fa4, "max_err": round(error, 4), "vs_picked_ms": current}
    if fa4 is None or fa4 >= current:
      turbo_opt.BACKEND = before
      if restore is not None:
        restore()
    else:
      report["attention"] = "flash_fa4"
  except Exception as error:  # noqa: BLE001
    report["fa4"] = f"unavailable ({type(error).__name__}: {error})"[:300]
    turbo_opt.BACKEND = before
    if restore is not None:
      try:
        restore()
      except Exception:  # noqa: BLE001
        pass
  del q, k, v, reference
  torch.cuda.empty_cache()


def _gray(width: int, height: int) -> str:
  import base64
  import io

  from PIL import Image

  buffer = io.BytesIO()
  Image.new("RGB", (width, height), (128, 128, 128)).save(buffer, format="JPEG")
  return base64.b64encode(buffer.getvalue()).decode()


def build(label: str):
  """final_app.build for Final12, with the attention kernel chosen per GPU."""
  import time

  import torch

  import fast_snapback
  import small_wins
  import snapshot_trim
  import text_trim
  import turbo_opt
  from engine import Engine

  import engine as engine_module

  engine_module.MAX_BATCH = 32  # the serving cap is 8; the B200 sweep goes past it
  started_build = time.time()
  engine = Engine(f"{WEIGHTS_ROOT}/bf16", label)
  engine.default_steps = 12
  pipe = engine.pipe
  transformer = pipe.conditional_transformer
  major, minor = torch.cuda.get_device_capability(0)
  report: dict = {"weights_load_seconds": engine.load_seconds, "steps": 12,
                  "capability": f"sm{major}{minor}", "torch": str(torch.__version__)}
  torch.backends.cudnn.benchmark = True
  turbo_opt.instrument(pipe)
  text_trim.install(pipe)
  fast_snapback.install()
  small_wins.install(pipe)
  turbo_opt.patch_attention(transformer)
  if major == 9:
    backend = "sdpa"
    try:
      _install_fa3()
      backend = "fa3"
    except Exception as error:  # noqa: BLE001
      report["fa3_error"] = f"{type(error).__name__}: {error}"
    turbo_opt.BACKEND = backend
    report["attention"] = backend
  else:
    report.update(turbo_opt.pick_attention_backend())
    report["attention"] = report["attention_backend"]
    if major >= 10:
      _try_fa4(report)
  small_wins.CACHE = small_wins.SKIP_LAST = True
  text_trim.ENABLED = fast_snapback.ENABLED = True
  report.update(turbo_opt.compile_blocks(transformer))
  started = time.time()
  for req in (  # 2K edits, landscape and portrait, plus square text-to-image
    {"images": [_gray(2048, 1536)], "long_side": 2048},
    {"images": [_gray(1536, 2048)], "long_side": 2048},
    {"width": 2048, "height": 2048},
  ):
    result = engine.run({"prompt": "warm up", "steps": 1, "seed": 1, **req})
    if "error" in result:
      raise RuntimeError(f"warm-up failed: {result['error']}")
  report["compile_and_warmup_seconds"] = round(time.time() - started, 1)
  torch.cuda.synchronize()
  torch.cuda.empty_cache()
  report["compile_helpers"] = snapshot_trim.shutdown_compile_helpers()
  report["build_seconds"] = round(time.time() - started_build, 1)
  engine.served = 0
  engine.build_report = report
  engine.built_unix = time.time()
  print("build report:", report)
  return engine


def _ready(engine) -> None:
  import time

  engine.container_ready_unix = time.time()


def _one(engine, item: dict, seed: int) -> dict:
  result = engine.run({"prompt": item["prompt"], "images": [item["image"]], "seed": seed,
                       "long_side": 2048})
  images = result.pop("images", None) or []
  result["image"] = images[0] if images else None
  result["built_unix"] = engine.built_unix
  result["build_report"] = engine.build_report
  return result


def _bench(engine, items: list[dict], batch_sizes: list[int], seed: int) -> dict:
  """Every item in turn on this warm container, then the batch-size test on items[0]."""
  out: dict = {"build_report": engine.build_report, "gpu": engine.gpu_name, "items": [],
               "batches": []}
  for item in items:
    result = engine.run({"prompt": item["prompt"], "images": [item["image"]], "seed": seed,
                         "long_side": 2048})
    result.pop("build_report", None)
    out["items"].append(result)
  first = items[0]
  for size in batch_sizes:
    req = {"prompt": first["prompt"], "images": [first["image"]], "seed": seed,
           "long_side": 2048, "batch": size}
    warm = engine.run({**req, "steps": 1})  # compile / allocate at this batch size, untimed
    if "error" in warm:
      out["batches"].append({"batch": size, "error": warm["error"]})
      break  # out of memory: every larger batch fails too
    result = engine.run(req)
    result.pop("images", None)
    result.pop("build_report", None)
    out["batches"].append(result)
    if "error" in result:
      break
  return out


class _Base:
  @modal.enter(snap=True)
  def load(self) -> None:
    self.engine = build(f"bench-{type(self).__name__}")

  @modal.enter(snap=False)
  def restored(self) -> None:
    _ready(self.engine)

  @modal.method()
  def one(self, item: dict, seed: int = 7) -> dict:
    return _one(self.engine, item, seed)

  @modal.method()
  def bench(self, items: list[dict], batch_sizes: list[int], seed: int = 7) -> dict:
    return _bench(self.engine, items, batch_sizes, seed)


@app.cls(**_settings("L40S"))
class L40S(_Base):
  pass


@app.cls(**_settings("A100-80GB"))
class A100(_Base):
  pass


@app.cls(**_settings("H100!"))
class H100(_Base):
  pass


@app.cls(**_settings("B200"))
class B200(_Base):
  pass


def _shrink(path: str) -> str:
  """Read a photo, cap the long side at 2048 (the engine does the exact resize), base64 JPEG."""
  import base64
  import io

  from PIL import Image, ImageOps

  image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
  image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
  buffer = io.BytesIO()
  image.save(buffer, format="JPEG", quality=95)
  return base64.b64encode(buffer.getvalue()).decode()


def _run_gpu(name: str, items: list[dict], colds: int, gap: int, batch_sizes: list[int],
             folder) -> dict:
  import base64
  import time

  cls = modal.Cls.from_name(APP_NAME, name)
  price = PRICE_PER_SECOND[name]
  sub = folder / name
  sub.mkdir(parents=True, exist_ok=True)
  log: dict = {"gpu_class": name, "price_per_second": price, "cold": [], "warm": None}
  for attempt in range(colds + 1):
    if attempt:
      time.sleep(gap)  # let the 2 s idle window close the container
    sent = time.time()
    try:
      result = cls().one.remote(items[attempt % len(items)])
    except Exception as error:  # noqa: BLE001
      log["cold"].append({"attempt": attempt, "error": f"{type(error).__name__}: {error}"[:500]})
      print(name, "cold", attempt, "error", error, flush=True)
      continue
    wall = round(time.time() - sent, 1)
    image = result.pop("image", None)
    if image:
      (sub / f"cold{attempt}.jpg").write_bytes(base64.b64decode(image))
    built = result.get("built_unix") or 0
    ready = result.get("container_ready_unix") or 0
    row = {
      "attempt": attempt, "end_to_end": wall,
      "restored_from_snapshot": bool(built and built < sent),
      "until_ready": round(ready - sent, 1) if ready else None,
      "inference": result.get("inference_seconds"), "cold_flag": result.get("cold_start"),
      "peak_gpu_memory_gb": result.get("peak_gpu_memory_gb"), "error": result.get("error"),
      "gpu": result.get("gpu"),
    }
    if attempt == 0:
      log["build_report"] = result.get("build_report")
    log["cold"].append(row)
    print(name, "cold", row, flush=True)
  sent = time.time()
  try:
    warm = cls().bench.remote(items, batch_sizes)
  except Exception as error:  # noqa: BLE001
    log["warm"] = {"error": f"{type(error).__name__}: {error}"[:500]}
    return log
  warm["wall_seconds_for_call"] = round(time.time() - sent, 1)
  for i, item in enumerate(warm["items"]):
    for image in item.pop("images", None) or []:
      (sub / f"{i + 1:02d}.jpg").write_bytes(base64.b64decode(image))
  times = [r["inference_seconds"] for r in warm["items"] if "inference_seconds" in r]
  if times:
    after = sorted(times[1:] or times)
    median = after[len(after) // 2]
    warm["stats"] = {
      "first": times[0], "median_after_first": median, "min": min(times), "max": max(times),
      "mean": round(sum(times) / len(times), 2),
      "gpu_cost_per_image_usd": round(median * price, 4),
      "peak_gpu_memory_gb": max(r.get("peak_gpu_memory_gb", 0) for r in warm["items"]),
    }
  for row in warm["batches"]:
    if "inference_seconds" in row:
      row["gpu_cost_per_image_usd"] = round(row["seconds_per_image"] * price, 4)
  log["warm"] = warm
  print(name, "warm", warm.get("stats"),
        [(r.get("batch"), r.get("seconds_per_image"), r.get("peak_gpu_memory_gb"), r.get("error"))
         for r in warm["batches"]], flush=True)
  return log


@app.local_entrypoint()
def compare(gpus: str = "L40S,A100,B200,H100", colds: int = 3, gap: int = 45,
            batch_sizes: str = "auto", manifest: str = "final-photos/manifest.json",
            out_dir: str = "results/gpu-compare") -> None:
  """All GPUs in parallel: cold starts (first builds the snapshot), then one warm run each."""
  import json
  import pathlib
  from concurrent.futures import ThreadPoolExecutor

  folder = pathlib.Path(out_dir)
  folder.mkdir(parents=True, exist_ok=True)
  photos = json.loads(pathlib.Path(manifest).read_text())
  base = pathlib.Path(manifest).parent
  items = [{"prompt": p["prompt"], "image": _shrink(str(base / p["file"]))} for p in photos]
  names = [g for g in gpus.split(",") if g]
  fixed = [int(s) for s in batch_sizes.split(",") if s] if batch_sizes != "auto" else None
  with ThreadPoolExecutor(len(names)) as pool:
    futures = {n: pool.submit(_run_gpu, n, items, colds, gap, fixed or BATCH_PLAN[n], folder)
               for n in names}
    results = {n: f.result() for n, f in futures.items()}
  (folder / "summary.json").write_text(json.dumps({"photos": photos, "gpus": results}, indent=2))
  print("saved", folder / "summary.json")
  for n, r in results.items():
    restores = [c["end_to_end"] for c in r["cold"] if c.get("restored_from_snapshot")]
    print(n, "first cold", (r["cold"][0] if r["cold"] else {}).get("end_to_end"),
          "restores", restores, "warm", (r.get("warm") or {}).get("stats"))
