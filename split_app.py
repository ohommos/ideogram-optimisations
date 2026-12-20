"""Stage 12: text encoder in its own container on a cheaper GPU, image model alone on the H100.

A separate Modal app (ideogram46-split), so the live app and its snapshots are untouched.

  QwenEncoder  (L4 by default): Qwen3-VL language model only, bf16, vision tower dropped.
               GPU memory snapshot holds ~14 GB of encoder weights.
  ImageModel   (H100): the stage-9 stack (mask-free attention, FA3, per-block compile,
               cached projections, last-block skip, fast snapback) WITHOUT the text encoder,
               so its snapshot is ~16 GB smaller. Warmed up at 1024, 2048, 2K edit and the
               test photo's shape before the snapshot.

One request = the caller spawns QwenEncoder.encode and calls ImageModel.run at the same
moment, passing the encoder's call id. Both containers cold-start in parallel; the image
container fetches the features (FunctionCall.get) right before the denoising loop needs
them. No third container.

Lossless: same math as stock. The features are computed on another GPU type, so kernel
rounding can differ (like stage 9's text trim). Every output is compared pixel by pixel with
the current best image for the same input, prompt and seed (results/stage-9/both_12.jpg:
stage-7 stack + text trim + fast snapback, 12 steps, seed 7).

  modal deploy split_app.py
  modal run split_app.py::bench --image results/stage-6/input.jpg \
    --prompt "make the jacket bright red, keep everything else the same"

bench: cold calls until both classes come back restored from a snapshot (Modal builds 2-3
per GPU type), then `cold` measured cold requests (each container stops right after
answering) and `warm` measured warm requests. Results, input copy and every output image go
to results/stage-12/.
"""

from __future__ import annotations

import os

import modal

APP_NAME = "ideogram46-split"
IDEOGRAM_COMMIT = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
FA3_REPO = "kernels-community/flash-attn3"
WEIGHTS_ROOT = "/weights"
HERE = os.path.dirname(os.path.abspath(__file__))
# Fallback list: Modal takes the first type with capacity, so a cold start never waits on one
# GPU type (the first attempt waited >600 s for an L4 that never came).
ENCODER_GPU = os.environ.get("SPLIT_ENCODER_GPU", "L4,A10G,L40S").split(",")
IMAGE_GPU = "H100"
SEED = 7
SNAPSHOT_GAP = 300  # a snap=False hook running later than this after the build = restored

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("ideogram46-weights")

base = (
  modal.Image.debian_slim(python_version="3.12")
  .apt_install("git", "libgl1", "libglib2.0-0", "build-essential")
  .pip_install("torch>=2.11", "torchvision")
  .pip_install(f"git+https://github.com/ideogram-oss/ideogram4.6@{IDEOGRAM_COMMIT}")
)
encoder_image = base.add_local_file(os.path.join(HERE, "split_text.py"), "/root/split_text.py")
image_model_image = base.pip_install("kernels")
for _name in ("engine.py", "turbo_opt.py", "small_wins.py", "fast_snapback.py",
              "snapshot_trim.py", "split_text.py"):
  image_model_image = image_model_image.add_local_file(os.path.join(HERE, _name), f"/root/{_name}")

SNAP = dict(volumes={WEIGHTS_ROOT: weights}, timeout=900, scaledown_window=2, max_containers=1,
            enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})


def _gpu_gb() -> float:
  import torch

  return round(torch.cuda.memory_allocated() / 1e9, 2)


def _stop_after(req: dict) -> bool:
  stop = bool(req.pop("shutdown_after", False))
  if stop:
    import modal.experimental

    modal.experimental.stop_fetching_inputs()
  return stop


@app.cls(image=encoder_image, gpu=ENCODER_GPU, **SNAP)
class QwenEncoder:
  @modal.enter(snap=True)
  def load(self) -> None:
    import time

    import torch
    from transformers import AutoModel, AutoTokenizer

    import split_text

    started = time.time()
    root = f"{WEIGHTS_ROOT}/bf16"
    self.tokenizer = AutoTokenizer.from_pretrained(f"{root}/tokenizer")
    model = AutoModel.from_pretrained(f"{root}/text_encoder", torch_dtype=torch.bfloat16)
    freed = split_text.drop_vision(model)
    self.model = model.to("cuda").eval()
    report = {"load_seconds": round(time.time() - started, 1), "vision_params_dropped": freed}
    for prompt in ("warm up", "warm up " * 100):  # kernels for short and long prompts
      for has_images in (False, True):
        split_text.encode(self.model, self.tokenizer, prompt, has_images)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    report["gpu_allocated_gb"] = _gpu_gb()
    report["gpu"] = torch.cuda.get_device_name(0)
    self.report = report
    self.built_unix = time.time()
    print("encoder build report:", report)

  @modal.enter(snap=False)
  def restored(self) -> None:
    import time

    self.ready_unix = time.time()
    self.from_snapshot = self.ready_unix - self.built_unix > SNAPSHOT_GAP
    self.served = 0

  @modal.method()
  def encode(self, req: dict) -> dict:
    import time

    import torch

    import split_text

    started = time.time()
    feats = split_text.encode(self.model, self.tokenizer, req["prompt"], bool(req.get("has_images")))
    torch.cuda.synchronize()
    seconds = time.time() - started
    out = split_text.to_bytes(feats)
    out["nbytes"] = len(out["data"])
    out.update(encode_seconds=round(seconds, 3), container_ready_unix=self.ready_unix,
               gpu=self.report.get("gpu"), encode_end_unix=time.time(),
               request_start_unix=started, from_snapshot=self.from_snapshot,
               first_request=self.served == 0, report=self.report if self.served == 0 else None)
    self.served += 1
    out["container_stopping"] = _stop_after(req)
    return out


def _install_fa3() -> str:
  from kernels import get_kernel

  import turbo_opt

  fa3 = get_kernel(FA3_REPO, version=1)
  stock = turbo_opt._attend

  def attend(q, k, v):  # noqa: ANN001, ANN202
    if turbo_opt.BACKEND != "fa3":
      return stock(q, k, v)
    out = fa3.flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    out = out[0] if isinstance(out, (tuple, list)) else out
    return out.transpose(1, 2)

  turbo_opt._attend = attend
  return "fa3"


@app.cls(image=image_model_image, gpu=IMAGE_GPU, **SNAP)
class ImageModel:
  @modal.enter(snap=True)
  def load(self) -> None:
    import gc
    import time

    import torch

    import fast_snapback
    import small_wins
    import snapshot_trim
    import split_text
    import turbo_opt
    from engine import Engine, _gray_data_url, warm_up

    self.engine = Engine(f"{WEIGHTS_ROOT}/bf16", "h100-bf16-split")
    pipe = self.engine.pipe
    report = {"weights_load_seconds": self.engine.load_seconds,
              "gpu_allocated_with_encoder_gb": _gpu_gb()}
    pipe.text_encoder = None  # the encoder lives in QwenEncoder; tokenizer stays here
    gc.collect()
    torch.cuda.empty_cache()
    report["gpu_allocated_without_encoder_gb"] = _gpu_gb()
    transformer = pipe.conditional_transformer
    split_text.install(pipe)       # before instrument, so encode_text timing covers the wait
    turbo_opt.instrument(pipe)
    fast_snapback.install()
    small_wins.install(pipe)
    turbo_opt.patch_attention(transformer)
    try:
      turbo_opt.BACKEND = _install_fa3()
    except Exception as error:  # noqa: BLE001
      turbo_opt.BACKEND = "sdpa"
      report["fa3_load_error"] = f"{type(error).__name__}: {error}"
    report["attention"] = turbo_opt.BACKEND
    small_wins.CACHE = small_wins.SKIP_LAST = True
    turbo_opt.compile_blocks(transformer)
    started = time.time()
    warm_up(self.engine)
    for w, h in ((1344, 2048), (2048, 1344)):  # the test photo's shape, both orientations
      result = self.engine.run({"prompt": "warm up", "images": [_gray_data_url(w, h)],
                                "long_side": 2048, "steps": 1, "seed": 4})
      if "error" in result:
        raise RuntimeError(result["error"])
    report["compile_and_warmup_seconds"] = round(time.time() - started, 1)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    report["compile_helpers"] = snapshot_trim.shutdown_compile_helpers()
    report["memory_at_snapshot"] = {k: v for k, v in snapshot_trim.memory_report().items()
                                    if k != "helpers"}
    self.engine.served = 0
    self.engine.build_report = report
    self.built_unix = time.time()
    print("image build report:", report)

  @modal.enter(snap=False)
  def restored(self) -> None:
    import time

    self.engine.container_ready_unix = time.time()
    self.from_snapshot = self.engine.container_ready_unix - self.built_unix > SNAPSHOT_GAP

  @modal.method()
  def run(self, req: dict) -> dict:
    import time

    import split_text

    call_id = req.pop("text_call_id")
    started = time.time()
    text: dict = {}

    def fetch():  # noqa: ANN202  called by the pipeline when it reaches text encoding
      text.update(modal.FunctionCall.from_id(call_id).get(timeout=240))
      text["received_unix"] = time.time()
      return split_text.from_bytes(text)

    split_text.PENDING = fetch
    stop = bool(req.get("shutdown_after"))
    req.pop("shutdown_after", None)
    result = self.engine.run(req)
    result.update(
      wait_for_text_seconds=split_text.LAST.get("wait_seconds"),
      text_features=split_text.LAST.get("features"),
      image_from_snapshot=self.from_snapshot,
      image_request_received_unix=started,
      encoder={k: v for k, v in text.items() if k != "data"},
    )
    if stop:
      _stop_after({"shutdown_after": True})
      result["container_stopping"] = True
    return result


# ------------------------------------------------------------------------------- benchmark
# Modal list prices per second (USD, Dec 2026 web page; check before relying on them).
PRICE = {"H100": 0.001192, "L40S": 0.000553, "A10": 0.000275, "L4": 0.000206}  # modal.com/pricing, Dec 2026


@app.local_entrypoint()
def bench(image: str, prompt: str, builds: int = 4, cold: int = 2, warm: int = 2, gap: int = 15,
          reference: str = "results/stage-9/both_12.jpg", out_dir: str = "results/stage-12") -> None:
  import base64
  import hashlib
  import io
  import json
  import pathlib
  import shutil
  import time

  import numpy as np
  from PIL import Image

  folder = pathlib.Path(out_dir)
  folder.mkdir(parents=True, exist_ok=True)
  shutil.copy(image, folder / ("input" + pathlib.Path(image).suffix))
  data = base64.b64encode(pathlib.Path(image).read_bytes()).decode()
  ref_px = np.asarray(Image.open(reference).convert("RGB")).astype(np.int16)
  enc_cls = modal.Cls.from_name(APP_NAME, "QwenEncoder")
  img_cls = modal.Cls.from_name(APP_NAME, "ImageModel")
  rows: list[dict] = []

  def call(kind: str, stop: bool) -> dict:
    started = time.time()
    fc = enc_cls().encode.spawn({"prompt": prompt, "has_images": True, "shutdown_after": stop})
    req = {"prompt": prompt, "images": [data], "long_side": 2048, "seed": SEED, "steps": 12,
           "text_call_id": fc.object_id, "shutdown_after": stop}
    result = img_cls().run.remote(req)
    total = time.time() - started
    if "error" in result:
      row = {"kind": kind, "error": result["error"]}
      rows.append(row)
      print(json.dumps(row))
      return row
    raw = base64.b64decode(result.pop("images")[0])
    name = f"{kind}-{len(rows) + 1}.jpg"
    (folder / name).write_bytes(raw)
    px = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).astype(np.int16)
    diff = np.abs(px - ref_px) if px.shape == ref_px.shape else None
    enc = result.get("encoder") or {}
    img_ready = (result.get("container_ready_unix") or started) - started
    enc_ready = (enc.get("container_ready_unix") or started) - started
    row = {
      "kind": kind, "file": name, "end_to_end": round(total, 2),
      "image_container_ready": round(img_ready, 2), "encoder_container_ready": round(enc_ready, 2),
      "wait_for_text": result.get("wait_for_text_seconds"),
      "encode_seconds": enc.get("encode_seconds"), "inference": result.get("inference_seconds"),
      "phases": result.get("phase_seconds"), "peak_gpu_gb": result.get("peak_gpu_memory_gb"),
      "image_from_snapshot": result.get("image_from_snapshot"),
      "encoder_from_snapshot": enc.get("from_snapshot"),
      "gpus": [result.get("gpu"), enc.get("gpu")],
      # field names shared with the site's whole-request charts (image container's view)
      "until_container_ready": round(img_ready, 2),
      "ready_to_request": round((result.get("request_start_unix") or 0)
                                - (result.get("container_ready_unix") or 0), 2),
      "text_transfer_seconds": round((enc.get("received_unix") or 0)
                                     - (enc.get("encode_end_unix") or 0), 3),
      "feature_bytes": enc.get("nbytes"),
      "text_features": result.get("text_features"), "n_text": (enc.get("shape") or [None])[0],
      "image_sha256": hashlib.sha256(raw).hexdigest()[:16],
      "vs_current_best": None if diff is None else {
        "mean": round(float(diff.mean()), 3), "max": int(diff.max()),
        "identical": bool((diff == 0).all())},
      "image_build_report": result.get("build_report"), "encoder_build_report": enc.get("report"),
    }
    rows.append(row)
    print(json.dumps({k: v for k, v in row.items() if not k.endswith("build_report")}))
    (folder / "bench.json").write_text(json.dumps(rows, indent=2))
    if stop:
      time.sleep(gap)  # let both containers stop so the next call is cold
    return row

  for _ in range(builds):  # snapshot-building cold starts, until both restore from snapshots
    r = call("build", stop=True)
    if r.get("image_from_snapshot") and r.get("encoder_from_snapshot"):
      break
  for _ in range(cold):
    call("cold", stop=True)
  for i in range(warm):
    call("warm", stop=i == warm - 1)

  ok = [r for r in rows if r["kind"] in ("cold", "warm") and "error" not in r]

  def cost(r: dict) -> float:
    """GPU seconds billed for one request (container start to answer), both containers."""
    img = r["end_to_end"] if r["kind"] == "cold" else r["inference"] + (r["wait_for_text"] or 0)
    enc = (r["encoder_container_ready"] + (r["encode_seconds"] or 0)) if r["kind"] == "cold" \
      else (r["encode_seconds"] or 0)
    enc_gpu = str((r.get("gpus") or [None, None])[1] or "")
    enc_price = next((v for k, v in PRICE.items() if k in enc_gpu.upper()), PRICE["L4"])
    return img * PRICE[IMAGE_GPU] + enc * enc_price

  summary = {"encoder_gpu": ENCODER_GPU, "image_gpu": IMAGE_GPU, "calls": len(ok),
             "rows": [{k: r.get(k) for k in ("kind", "end_to_end", "image_container_ready",
                                             "encoder_container_ready", "wait_for_text",
                                             "inference", "vs_current_best")} for r in ok],
             "gpu_cost_per_request_usd": [round(cost(r), 4) for r in ok],
             "image_hashes": sorted({r["image_sha256"] for r in ok})}
  print("summary", json.dumps(summary, indent=1))
  (folder / "summary.json").write_text(json.dumps(summary, indent=2))
