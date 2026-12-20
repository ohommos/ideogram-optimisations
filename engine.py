"""Shared inference engine for Ideogram 4.6 Dev test endpoints (Modal and RunPod).

Magic prompt is always off: the prompt goes to the model exactly as written.
"""

from __future__ import annotations

import base64
import io
import time
import urllib.request
from typing import Any

MAX_BATCH = 8


def _round_down(value: int, multiple: int) -> int:
  return max(multiple, (value // multiple) * multiple)


def _load_image(source: str):
  from PIL import Image

  if source.startswith("http://") or source.startswith("https://"):
    with urllib.request.urlopen(source, timeout=30) as response:  # noqa: S310
      data = response.read()
  else:
    head, sep, tail = source.partition(",")
    if sep and head.endswith(";base64"):  # strip a browser-style URL prefix
      source = tail
    data = base64.b64decode(source)
  return Image.open(io.BytesIO(data)).convert("RGB")


def _resize_long_side(image, long_side: int):
  """Scale so the longer side is `long_side`, both sides multiples of 32."""
  from PIL import Image

  width, height = image.size
  scale = long_side / max(width, height)
  new_w = _round_down(round(width * scale), 32)
  new_h = _round_down(round(height * scale), 32)
  if (new_w, new_h) == image.size:
    return image
  return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _encode(image, fmt: str) -> str:
  buffer = io.BytesIO()
  if fmt == "png":
    image.save(buffer, format="PNG")
  else:
    image.save(buffer, format="JPEG", quality=92)
  return base64.b64encode(buffer.getvalue()).decode()


def _gray_data_url(width: int, height: int) -> str:
  import io

  from PIL import Image

  buffer = io.BytesIO()
  Image.new("RGB", (width, height), (128, 128, 128)).save(buffer, format="PNG")
  return base64.b64encode(buffer.getvalue()).decode()  # raw base64; _load_image accepts it


def warm_up(engine) -> float:
  """One-step runs at the sizes the tester uses (1024 and 2K text-to-image, 2K edit), so
  every GPU kernel is chosen and compiled before the snapshot. The first real request after
  a restore then runs at warm speed."""
  started = time.time()
  for req in (
    {"prompt": "warm up", "width": 1024, "height": 1024, "steps": 1, "seed": 1},
    {"prompt": "warm up", "width": 2048, "height": 2048, "steps": 1, "seed": 2},
    {"prompt": "warm up", "images": [_gray_data_url(2048, 1536)], "long_side": 2048, "steps": 1, "seed": 3},
  ):
    result = engine.run(req)
    if "error" in result:
      raise RuntimeError(f"warm-up failed: {result['error']}")
  engine.served = 0
  # Give back the activation memory the 2K runs left in PyTorch's cache, so the snapshot
  # holds only the weights (smaller snapshot = faster restore). Ideogram's pipeline only.
  try:
    import torch

    if hasattr(engine, "pipe"):
      torch.cuda.synchronize()
      torch.cuda.empty_cache()
  except Exception:  # noqa: BLE001
    pass
  return round(time.time() - started, 1)


class Engine:
  """Loads the pipeline once per container and serves requests."""

  def __init__(self, weights_dir: str, label: str) -> None:
    import torch
    from ideogram4 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig

    self.label = label
    self.weights_dir = weights_dir
    started = time.time()
    config = Ideogram4_6PipelineConfig()
    config.weights_repo = weights_dir
    self.pipe = Ideogram4_6Pipeline.from_pretrained(
      config=config, device="cuda", dtype=torch.bfloat16
    )
    self.load_seconds = round(time.time() - started, 1)
    self.served = 0
    self.container_ready_unix = 0.0
    self.default_steps = 12
    self.build_report: dict[str, Any] | None = None
    self.gpu_name = torch.cuda.get_device_name(0)
    self.gpu_total_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)

  def _phases(self, total: float) -> dict[str, float] | None:
    timings = dict(getattr(self.pipe, "_timings", {}) or {})
    if not timings:
      return None
    timings["denoise_and_other"] = round(total - sum(timings.values()), 3)
    return timings

  def run(self, req: dict[str, Any]) -> dict[str, Any]:
    import torch

    prompt = (req.get("prompt") or "").strip()
    if not prompt:
      return {"error": "prompt is required"}
    batch = int(req.get("batch", 1))
    if not 1 <= batch <= MAX_BATCH:
      return {"error": f"batch must be 1 to {MAX_BATCH}"}
    steps = int(req.get("steps") or self.default_steps)
    if not 1 <= steps <= 50:
      return {"error": "steps must be 1 to 50"}
    seed = req.get("seed")
    seed = int(seed) if seed not in (None, "") else int(time.time()) % 2**31
    fmt = "png" if req.get("format") == "png" else "jpeg"
    snapback = bool(req.get("snapback", True))

    references = [_load_image(s) for s in (req.get("images") or [])]
    long_side = req.get("long_side", 2048)
    if references and long_side:
      references = [_resize_long_side(image, int(long_side)) for image in references]

    width = req.get("width")
    height = req.get("height")
    if not references and (not width or not height):
      width, height = 2048, 2048
    width = _round_down(int(width), 16) if width else None
    height = _round_down(int(height), 16) if height else None

    first_request = self.served == 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    try:
      images = self.pipe(
        [prompt] * batch,
        reference_images=[references] * batch if references else None,
        height=height,
        width=width,
        num_steps=steps,
        seed=seed,
        raise_on_caption_issues=False,
        snapback=snapback,
      )
    except torch.cuda.OutOfMemoryError:
      torch.cuda.empty_cache()
      return {
        "error": "out of GPU memory: try a smaller batch, a smaller long_side or a lower resolution",
        "endpoint": self.label,
        "gpu": self.gpu_name,
      }
    except ValueError as error:
      return {"error": str(error), "endpoint": self.label}
    torch.cuda.synchronize()
    seconds = time.time() - started
    self.served += 1

    out_w, out_h = images[0].size
    return {
      "endpoint": self.label,
      "gpu": self.gpu_name,
      "gpu_memory_gb": self.gpu_total_gb,
      "weights": self.weights_dir.rstrip("/").rsplit("/", 1)[-1] + " (Ideogram pipeline)",
      "images": [_encode(image, fmt) for image in images],
      "format": fmt,
      "width": out_w,
      "height": out_h,
      "batch": batch,
      "steps": steps,
      "seed": seed,
      "reference_count": len(references),
      "reference_sizes": [list(image.size) for image in references],
      "inference_seconds": round(seconds, 2),
      "seconds_per_image": round(seconds / batch, 2),
      "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
      "peak_memory_note": "PyTorch peak allocated memory during this request",
      "cold_start": first_request,
      "model_load_seconds": self.load_seconds if first_request else 0,
      "phase_seconds": self._phases(seconds),
      "build_report": self.build_report if first_request else None,
      "container_ready_unix": self.container_ready_unix,
      "request_start_unix": started,
    }
