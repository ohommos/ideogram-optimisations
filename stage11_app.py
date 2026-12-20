"""Stage 11 test: ideas 3-6 (stage11_opts.py) on top of the stage-9 stack.

A separate Modal app (ideogram46-stage10: the name it ran under, kept so its history matches), so the live app and its snapshots are untouched.
One H100 container, one function call, no deploy:

  modal run stage11_app.py --image results/stage-6/input.jpg \
    --prompt "make the jacket bright red, keep everything else the same"

Baseline in every stage = the stage-9 stack: mask-free attention, FlashAttention 3, per-block
torch.compile, cached projections, last-block skip, text trim, fast snapback.
12 steps: each option alone (rows, fuse, vae) and all three. Then Turbo 8 (TurboTime merged,
test only: non-commercial licence): baseline, all three, and all three with the blocks
recompiled in max-autotune mode. Each stage: a 1-step warm-up (recompiles where needed), then
`reps` timed runs, the fastest reported. Saves images, summary.json and pixel differences
under results/stage-11/.
"""

from __future__ import annotations

import os

import modal

IDEOGRAM_COMMIT = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
FA3_REPO = "kernels-community/flash-attn3"
TURBO_LORA_FILE = "ideogram_4_turbotime_v1.safetensors"
WEIGHTS_ROOT = "/weights"
HERE = os.path.dirname(os.path.abspath(__file__))

app = modal.App("ideogram46-stage10")
weights = modal.Volume.from_name("ideogram46-weights")

image = (
  modal.Image.debian_slim(python_version="3.12")
  .apt_install("git", "libgl1", "libglib2.0-0", "build-essential")
  .pip_install("torch>=2.11", "torchvision")
  .pip_install(f"git+https://github.com/ideogram-oss/ideogram4.6@{IDEOGRAM_COMMIT}")
  .pip_install("kernels")
)
for _name in ("engine.py", "turbo_opt.py", "small_wins.py", "text_trim.py", "fast_snapback.py",
              "stage11_opts.py"):
  image = image.add_local_file(os.path.join(HERE, _name), f"/root/{_name}")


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


@app.function(image=image, gpu="H100", volumes={WEIGHTS_ROOT: weights}, timeout=1800,
              scaledown_window=2)
def stage11(image_b64: str, prompt: str, seed: int = 7, reps: int = 2) -> dict:
  import time
  import traceback

  import torch

  import fast_snapback
  import small_wins
  import stage11_opts
  import text_trim
  import turbo_opt
  from engine import Engine

  out: dict = {"torch": str(torch.__version__)}
  engine = Engine(f"{WEIGHTS_ROOT}/bf16", "h100-bf16-stage11")
  pipe = engine.pipe
  transformer = pipe.conditional_transformer
  turbo_opt.instrument(pipe)        # times text encoding and VAE decode
  text_trim.install(pipe)           # after instrument: the timing then covers the trimmed call
  fast_snapback.install()
  small_wins.install(pipe)
  stage11_opts.install(pipe)       # all options start off
  turbo_opt.patch_attention(transformer)
  backend = "sdpa"
  try:
    _install_fa3()
    backend = "fa3"
  except Exception as error:  # noqa: BLE001
    out["fa3_load_error"] = f"{type(error).__name__}: {error}"
  turbo_opt.BACKEND = backend
  small_wins.CACHE = small_wins.SKIP_LAST = True
  turbo_opt.compile_blocks(transformer)
  out["weights_load_seconds"] = engine.load_seconds
  out["attention"] = backend
  req = {"prompt": prompt, "images": [image_b64], "long_side": 2048, "seed": seed}

  started = time.time()
  engine.run({**req, "steps": 1})   # compile at this photo's shape
  out["warmup_seconds"] = round(time.time() - started, 1)

  def stage(key: str, steps: int, rows: bool, fuse: bool, vae: bool) -> None:
    stage11_opts.ROWS, stage11_opts.FUSE, stage11_opts.VAE = rows, fuse, vae
    small_wins.clear()
    try:
      started = time.time()
      engine.run({**req, "steps": 1})  # recompiles if a switch changed a compiled graph
      out[f"{key}_warmup_seconds"] = round(time.time() - started, 1)
      runs = []
      for _ in range(max(1, reps)):
        result = engine.run({**req, "steps": steps})
        phases = result.get("phase_seconds") or {}
        phases["snapback"] = round(fast_snapback.LAST_SECONDS, 3)
        if "denoise_and_other" in phases:
          phases["denoise_and_other"] = round(phases["denoise_and_other"] - phases["snapback"], 3)
        result["phase_seconds"] = phases
        runs.append(result)
      best = min(runs, key=lambda r: r.get("inference_seconds", 1e9))
      best["rep_seconds"] = [r.get("inference_seconds") for r in runs]
      best["config"] = {"rows": rows, "fuse": fuse, "vae": vae, "attention": backend}
      out[key] = best
    except Exception as error:  # noqa: BLE001
      out[f"{key}_error"] = f"{type(error).__name__}: {error}"
      out[f"{key}_traceback"] = traceback.format_exc()[-3000:]

  stage("base_12", 12, False, False, False)
  stage("rows_12", 12, True, False, False)
  stage("fuse_12", 12, False, True, False)
  stage("vae_12", 12, False, False, True)
  stage("all_12", 12, True, True, True)
  try:  # idea 3: PNG level, on a decoded output image
    import base64 as b64
    import io as _io

    from PIL import Image

    raw = b64.b64decode(out["base_12"]["images"][0])
    out["png_test"] = stage11_opts.png_seconds(Image.open(_io.BytesIO(raw)).convert("RGB"))
  except Exception as error:  # noqa: BLE001
    out["png_test_error"] = f"{type(error).__name__}: {error}"
  out["turbo_merge"] = turbo_opt.merge_lora(transformer, f"{WEIGHTS_ROOT}/turbo/{TURBO_LORA_FILE}")
  stage11_opts.build_fused(transformer)  # w13 again, from the merged weights
  stage("base_turbo_8", 8, False, False, False)
  stage("all_turbo_8", 8, True, True, True)
  try:
    started = time.time()
    out["autotune"] = stage11_opts.autotune_blocks(transformer)
    stage("autotune_turbo_8", 8, True, True, True)
    out["autotune_compile_seconds"] = round(time.time() - started, 1)
  except Exception as error:  # noqa: BLE001
    out["autotune_error"] = f"{type(error).__name__}: {error}"
  stage11_opts.ROWS = stage11_opts.FUSE = stage11_opts.VAE = False
  return out


@app.local_entrypoint()
def main(image: str, prompt: str, out_dir: str = "results/stage-11", reps: int = 2) -> None:
  import base64
  import io
  import json
  import pathlib

  import numpy as np
  from PIL import Image

  folder = pathlib.Path(out_dir)
  folder.mkdir(parents=True, exist_ok=True)
  data = pathlib.Path(image).read_bytes()
  result = stage11.remote(base64.b64encode(data).decode(), prompt, reps=reps)
  pixels = {}
  for key, value in result.items():
    if isinstance(value, dict) and "images" in value:
      raw = base64.b64decode(value.pop("images")[0])
      (folder / f"{key}.jpg").write_bytes(raw)
      value["file"] = f"{key}.jpg"
      pixels[key] = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).astype(np.int16)
  diffs, speed = {}, {}
  for key in pixels:
    base = "base_12" if key.endswith("_12") else "base_turbo_8"
    if key == base or base not in pixels:
      continue
    d = np.abs(pixels[key] - pixels[base])
    diffs[f"{key}_vs_{base}"] = {"mean": round(float(d.mean()), 3), "max": int(d.max()),
                                 "identical": bool((d == 0).all())}
    t0, t1 = result[base]["inference_seconds"], result[key]["inference_seconds"]
    speed[f"{key}_vs_{base}"] = {"seconds": [t0, t1], "saved": round(t0 - t1, 3),
                                 "percent": round(100 * (t0 - t1) / t0, 1)}
  result["pixel_diffs"] = diffs
  result["speed_vs_base"] = speed
  (folder / "summary.json").write_text(json.dumps(result, indent=2))
  print(json.dumps({k: v for k, v in result.items() if k in ("pixel_diffs", "speed_vs_base", "png_test", "autotune_compile_seconds")}, indent=2))
  for key, value in result.items():
    if isinstance(value, dict) and "phase_seconds" in value:
      print(key, value["inference_seconds"], value["rep_seconds"], value["phase_seconds"],
            value.get("peak_gpu_memory_gb"))
