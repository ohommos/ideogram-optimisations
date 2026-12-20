"""Final deployment: two standalone endpoints, each one H100 container with the text encoder inside.

  Final12      bf16, 12 steps, no LoRA                       (commercially usable)
  FinalTurbo8  bf16 + TurboTime LoRA merged, 8 steps          (TurboTime is NON-COMMERCIAL: test only)

Both carry the full lossless stack measured in stages 5-11: mask-free attention, FlashAttention 3,
per-block torch.compile, cached projections, last-block skip (stage 7), text encoder on the text
tokens only and snapback on the edited area (stage 9), compile helpers closed before the snapshot
(stage 10). Output is JPEG (PNG encoding costs ~0.86 s). The text encoder is NOT split out.

Separate app (ideogram46-final), so the earlier apps and their snapshots are untouched.
GPU memory snapshots are on: the first cold starts after a deploy build the snapshot (slow,
~3-4 min), later cold starts restore it. Idle window 2 s, at most one container per endpoint.

Security, two layers:
  1. Modal proxy auth (requires_proxy_auth=True): requests without valid Modal-Key / Modal-Secret
     headers (a proxy auth token from the Modal dashboard) get 401 from Modal before any GPU starts.
  2. The password in the JSON body ("token"), checked against the Modal secret ideogram-api
     (API_TOKEN), the same one the tester server uses.

  modal deploy final_app.py
  POST [Final12 generate URL], headers Modal-Key / Modal-Secret,
       {"token": "...", "prompt": "...", "images": ["(base64 or https URL)"], "seed": 7}

Request contract (JSON body; everything except token and prompt is optional):
  token       password (Modal secret ideogram-api)
  prompt      edit or generation prompt
  images      list of reference photos, base64 or https URL (an edit when given)
  steps       default 12 on Final12, 8 on FinalTurbo8 (1-50)
  long_side   edits: long side of the working size, default 2048 (2K)
  width, height  text-to-image size, default 2048 x 2048
  seed        default: time-based
  batch       images per request, default 1 (max 8)
  format      "jpeg" (default) or "png"
  snapback    default true
Response: {"images": [base64 ...], "width", "height", "steps", "seed", "inference_seconds", ...}

Snapshots build by themselves on the first cold starts after a deploy (no pre-warming needed).

Report run (hot: all photos in one call per endpoint, so each container stays warm):
  modal run final_app.py::report --manifest final-photos/manifest.json
"""

from __future__ import annotations

import os

import modal

APP_NAME = "ideogram46-final"
IDEOGRAM_COMMIT = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
FA3_REPO = "kernels-community/flash-attn3"
TURBO_LORA_FILE = "ideogram_4_turbotime_v1.safetensors"
WEIGHTS_ROOT = "/weights"
HERE = os.path.dirname(os.path.abspath(__file__))
H100_PER_SECOND = 0.001192  # Modal list price, Dec 2026 (GPU only; CPU/RAM extra and small)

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

SETTINGS = dict(
  image=image,
  gpu="H100",
  volumes={WEIGHTS_ROOT: weights},
  timeout=1800,
  scaledown_window=2,
  max_containers=1,
  secrets=[modal.Secret.from_name("ideogram-api")],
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


def _gray(width: int, height: int) -> str:
  import base64
  import io

  from PIL import Image

  buffer = io.BytesIO()
  Image.new("RGB", (width, height), (128, 128, 128)).save(buffer, format="JPEG")
  return base64.b64encode(buffer.getvalue()).decode()


def build(label: str, steps: int, lora: str | None):
  """Load, optimise, warm up at the serving shapes. Runs once, before the snapshot."""
  import time

  import torch

  import fast_snapback
  import small_wins
  import snapshot_trim
  import text_trim
  import turbo_opt
  from engine import Engine

  engine = Engine(f"{WEIGHTS_ROOT}/bf16", label)
  engine.default_steps = steps
  pipe = engine.pipe
  transformer = pipe.conditional_transformer
  report: dict = {"weights_load_seconds": engine.load_seconds, "steps": steps}
  torch.backends.cudnn.benchmark = True
  if lora:
    report.update(turbo_opt.merge_lora(transformer, lora))
  turbo_opt.instrument(pipe)
  text_trim.install(pipe)
  fast_snapback.install()
  small_wins.install(pipe)
  turbo_opt.patch_attention(transformer)
  backend = "sdpa"
  try:
    _install_fa3()
    backend = "fa3"
  except Exception as error:  # noqa: BLE001
    report["fa3_error"] = f"{type(error).__name__}: {error}"
  turbo_opt.BACKEND = backend
  small_wins.CACHE = small_wins.SKIP_LAST = True
  text_trim.ENABLED = fast_snapback.ENABLED = True
  report.update(turbo_opt.compile_blocks(transformer))
  report["attention"] = backend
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
  engine.served = 0
  engine.build_report = report
  engine.built_unix = time.time()
  print("build report:", report)
  return engine


def _authorized(engine, req: dict) -> dict:
  import hmac

  token = str(req.pop("token", ""))
  if not hmac.compare_digest(token, os.environ["API_TOKEN"]):
    return {"error": "unauthorized"}
  return engine.run(req)


def _ready(engine) -> None:
  import time

  now = time.time()
  engine.container_ready_unix = now
  engine.from_snapshot = now - engine.built_unix > 300


def _bench(engine, items: list[dict], batch_sizes: list[int], seed: int) -> dict:
  """Every item in turn on this warm container, then the batch-size test on items[0]."""
  out: dict = {"from_snapshot": engine.from_snapshot, "build_report": engine.build_report,
               "gpu": engine.gpu_name, "steps": engine.default_steps, "items": [], "batches": []}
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
      continue
    result = engine.run(req)
    images = result.pop("images", None) or []
    result.pop("build_report", None)
    result["images"] = images[:2]
    out["batches"].append(result)
  return out


@app.cls(**SETTINGS)
class Final12:
  @modal.enter(snap=True)
  def load(self) -> None:
    self.engine = build("final-12", 12, None)

  @modal.enter(snap=False)
  def restored(self) -> None:
    _ready(self.engine)

  @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
  def generate(self, req: dict) -> dict:
    return _authorized(self.engine, req)

  @modal.method()
  def bench(self, items: list[dict], batch_sizes: list[int], seed: int = 7) -> dict:
    return _bench(self.engine, items, batch_sizes, seed)


@app.cls(**SETTINGS)
class FinalTurbo8:
  @modal.enter(snap=True)
  def load(self) -> None:
    self.engine = build("final-turbo-8", 8, f"{WEIGHTS_ROOT}/turbo/{TURBO_LORA_FILE}")

  @modal.enter(snap=False)
  def restored(self) -> None:
    _ready(self.engine)

  @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
  def generate(self, req: dict) -> dict:
    return _authorized(self.engine, req)

  @modal.method()
  def bench(self, items: list[dict], batch_sizes: list[int], seed: int = 7) -> dict:
    return _bench(self.engine, items, batch_sizes, seed)


def _shrink(path: str) -> str:
  """Read a photo, cap the long side at 2048 (the endpoint does the exact resize), base64 JPEG."""
  import base64
  import io

  from PIL import Image, ImageOps

  image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
  image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
  buffer = io.BytesIO()
  image.save(buffer, format="JPEG", quality=95)
  return base64.b64encode(buffer.getvalue()).decode()


@app.local_entrypoint()
def report(manifest: str = "final-photos/manifest.json", out_dir: str = "results/final",
           batch_sizes: str = "1,2,3,4", only: str = "Final12,FinalTurbo8") -> None:
  """Runs both deployed endpoints in parallel, one hot call each, and saves everything."""
  import base64
  import json
  import pathlib
  import time

  folder = pathlib.Path(out_dir)
  folder.mkdir(parents=True, exist_ok=True)
  photos = json.loads(pathlib.Path(manifest).read_text())
  base = pathlib.Path(manifest).parent
  items = [{"prompt": p["prompt"], "image": _shrink(str(base / p["file"]))} for p in photos]
  sizes = [int(s) for s in batch_sizes.split(",") if s]
  calls = {}
  for name in only.split(","):
    cls = modal.Cls.from_name(APP_NAME, name)
    calls[name] = (time.time(), cls().bench.spawn(items, sizes))
  summary: dict = {"photos": photos, "models": {}}
  for name, (started, call) in calls.items():
    result = call.get()
    wall = round(time.time() - started, 1)
    sub = folder / name
    sub.mkdir(exist_ok=True)
    for i, item in enumerate(result["items"]):
      for image in item.pop("images", None) or []:
        (sub / f"{i + 1:02d}.jpg").write_bytes(base64.b64decode(image))
        item["file"] = f"{name}/{i + 1:02d}.jpg"
    for row in result["batches"]:
      for j, image in enumerate(row.pop("images", None) or []):
        (sub / f"batch{row['batch']}-{j + 1}.jpg").write_bytes(base64.b64decode(image))
    times = [r["inference_seconds"] for r in result["items"] if "inference_seconds" in r]
    result["wall_seconds_for_call"] = wall
    if times:
      warm = times[1:] or times
      result["stats"] = {
        "first": times[0], "median_after_first": sorted(warm)[len(warm) // 2],
        "min": min(times), "max": max(times), "mean": round(sum(times) / len(times), 2),
        "gpu_cost_per_image_usd": round(sum(times) / len(times) * H100_PER_SECOND, 4),
      }
    for row in result["batches"]:
      if "inference_seconds" in row:
        row["seconds_per_image"] = round(row["inference_seconds"] / row["batch"], 2)
        row["gpu_cost_per_image_usd"] = round(row["seconds_per_image"] * H100_PER_SECOND, 4)
    summary["models"][name] = result
    print(name, json.dumps(result.get("stats")), "batches:",
          [(r.get("batch"), r.get("seconds_per_image"), r.get("peak_gpu_memory_gb"), r.get("error"))
           for r in result["batches"]])
  (folder / "summary.json").write_text(json.dumps(summary, indent=2))
  print("saved", folder / "summary.json")


@app.local_entrypoint()
def smoke(target: str = "Final12", image: str = "", prompt: str = "make the shirt deep red",
          out: str = "") -> None:
  """One request through the public HTTPS endpoint with the password, timed end to end."""
  import base64
  import json
  import time
  import urllib.request

  url = modal.Cls.from_name(APP_NAME, target)().generate.get_web_url()
  body = {"token": os.environ["API_TOKEN"], "prompt": prompt, "seed": 7}
  if image:
    body["images"] = [_shrink(image)]
  started = time.time()
  headers = {"Content-Type": "application/json"}
  if os.environ.get("MODAL_PROXY_KEY"):  # proxy auth token from the Modal dashboard
    headers["Modal-Key"] = os.environ["MODAL_PROXY_KEY"]
    headers["Modal-Secret"] = os.environ["MODAL_PROXY_SECRET"]
  request = urllib.request.Request(url, json.dumps(body).encode(), headers)
  with urllib.request.urlopen(request, timeout=1200) as response:  # noqa: S310
    result = json.loads(response.read())
  total = round(time.time() - started, 1)
  images = result.pop("images", None) or []
  if out and images:
    with open(out, "wb") as handle:
      handle.write(base64.b64decode(images[0]))
  ready = result.get("container_ready_unix") or 0
  begun = result.get("request_start_unix") or 0
  print(json.dumps({"url": url, "end_to_end": total, "until_ready": round(ready - started, 1) if ready else None,
                    "inference": result.get("inference_seconds"), "phases": result.get("phase_seconds"),
                    "cold": result.get("cold_start"), "error": result.get("error"),
                    "build_report": result.get("build_report")}, indent=1))
