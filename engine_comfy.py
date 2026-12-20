"""int8 Ideogram 4.6 Dev through headless ComfyUI, same request/response format as engine.Engine.

Graph mirrors ComfyUI's official "image_ideogram_4_6_*" templates with the magic prompt
branch removed: UNETLoader (int8 convrot) + CLIPLoader (ideogram4) + flux2 VAE,
Ideogram4Scheduler (12 steps, mu 1.25, std 2.25, alpha 0.25), euler, BasicGuider (no CFG),
ReferenceMultiLatent for edits and Ideogram46Snapback.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

from engine import MAX_BATCH, _encode, _load_image, _resize_long_side, _round_down

COMFY_DIR = "/opt/ComfyUI"
COMFY_URL = "http://127.0.0.1:8188"
MODEL_FILES = {
  "diffusion_models": "ideogram_4.6_int8_convrot.safetensors",
  "text_encoders": "qwen3vl_8b_int8_convrot.safetensors",
  "vae": "flux2-vae.safetensors",
}


def _http(path: str, data: bytes | None = None, headers: dict | None = None, timeout: int = 30):
  request = urllib.request.Request(COMFY_URL + path, data=data, headers=headers or {})
  with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
    return response.read()


def _gpu_memory_used_gb() -> float:
  out = subprocess.run(
    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
    capture_output=True, text=True, check=False,
  ).stdout.strip().splitlines()
  return round(int(out[0]) / 1024, 2) if out else 0.0


class ComfyEngine:
  def __init__(self, weights_dir: str, label: str) -> None:
    self.label = label
    self.weights_dir = weights_dir
    started = time.time()
    for folder, name in MODEL_FILES.items():
      target = os.path.join(COMFY_DIR, "models", folder, name)
      os.makedirs(os.path.dirname(target), exist_ok=True)
      if not os.path.exists(target):
        os.symlink(os.path.join(weights_dir, folder, name), target)
    self.proc = subprocess.Popen(
      ["python", "main.py", "--listen", "127.0.0.1", "--port", "8188", "--disable-auto-launch"],
      cwd=COMFY_DIR,
    )
    for _ in range(300):
      try:
        _http("/system_stats", timeout=2)
        break
      except Exception:  # noqa: BLE001
        time.sleep(1)
    else:
      raise RuntimeError("ComfyUI did not start")
    # Warm-up so the model load is part of container start, not the first request.
    warm = self._run_graph(self._graph("warm up", [], 512, 512, 1, 1, 0, False))
    if "error" in warm:
      raise RuntimeError(f"ComfyUI warm-up failed: {warm['error']}")
    self.load_seconds = round(time.time() - started, 1)
    self.served = 0
    self.restored_from_snapshot = False
    self.loaded_at = time.time()
    stats = json.loads(_http("/system_stats"))
    device = stats["devices"][0]
    self.gpu_name = device.get("name", "cuda")
    self.gpu_total_gb = round(device.get("vram_total", 0) / 1e9, 1)

  # ---- graph ---------------------------------------------------------------
  def _graph(self, prompt, ref_names, width, height, batch, steps, seed, snapback) -> dict:
    g: dict[str, Any] = {
      "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": MODEL_FILES["diffusion_models"], "weight_dtype": "default"}},
      "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": MODEL_FILES["text_encoders"], "type": "ideogram4", "device": "default"}},
      "vae": {"class_type": "VAELoader", "inputs": {"vae_name": MODEL_FILES["vae"]}},
      "text": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["clip", 0]}},
      "sampler": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
      "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
      "sigmas": {"class_type": "Ideogram4Scheduler", "inputs": {
        "steps": steps, "width": width, "height": height, "mu": 1.25, "std": 2.25, "alpha": 0.25}},
    }
    if ref_names:
      ref_inputs: dict[str, Any] = {"positive": ["text", 0], "vae": ["vae", 0], "resolution": "keep resolution"}
      for i, name in enumerate(ref_names):
        g[f"load{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        ref_inputs[f"images.image{i}"] = [f"load{i}", 0]
      g["refs"] = {"class_type": "ReferenceMultiLatent", "inputs": ref_inputs}
      cond = ["refs", 0]
      latent = ["refs", 2]
      if batch > 1:
        g["repeat"] = {"class_type": "RepeatLatentBatch", "inputs": {"samples": ["refs", 2], "amount": batch}}
        latent = ["repeat", 0]
    else:
      g["empty"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": batch}}
      cond = ["text", 0]
      latent = ["empty", 0]
    g["guider"] = {"class_type": "BasicGuider", "inputs": {"model": ["unet", 0], "conditioning": cond}}
    g["sample"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
      "noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler", 0],
      "sigmas": ["sigmas", 0], "latent_image": latent}}
    g["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}}
    image = ["decode", 0]
    if ref_names and snapback:
      g["snap"] = {"class_type": "Ideogram46Snapback", "inputs": {
        "image": image, "reference": ["load0", 0],
        "change_threshold": 15.0, "blur": 8.0, "feather": 60.0, "shade_match": True}}
      image = ["snap", 0]
    g["save"] = {"class_type": "SaveImage", "inputs": {"images": image, "filename_prefix": "api"}}
    return g

  def _run_graph(self, graph: dict) -> dict:
    body = json.dumps({"prompt": graph, "client_id": str(uuid.uuid4())}).encode()
    try:
      reply = json.loads(_http("/prompt", body, {"content-type": "application/json"}))
    except urllib.error.HTTPError as error:  # type: ignore[attr-defined]
      return {"error": f"ComfyUI rejected the graph: {error.read().decode()[:2000]}"}
    prompt_id = reply["prompt_id"]
    while True:
      history = json.loads(_http(f"/history/{prompt_id}"))
      if prompt_id in history:
        entry = history[prompt_id]
        status = entry.get("status", {})
        if status.get("status_str") == "error":
          messages = [m for m in status.get("messages", []) if m[0] == "execution_error"]
          return {"error": f"ComfyUI error: {json.dumps(messages)[:2000]}"}
        images = []
        for output in entry.get("outputs", {}).values():
          for info in output.get("images", []):
            query = urllib.parse.urlencode(info)
            images.append(_http(f"/view?{query}", timeout=120))
        return {"images": images}
      time.sleep(0.2)

  # ---- request -------------------------------------------------------------
  def run(self, req: dict[str, Any]) -> dict[str, Any]:
    from PIL import Image
    import io

    prompt = (req.get("prompt") or "").strip()
    if not prompt:
      return {"error": "prompt is required"}
    batch = int(req.get("batch", 1))
    if not 1 <= batch <= MAX_BATCH:
      return {"error": f"batch must be 1 to {MAX_BATCH}"}
    steps = int(req.get("steps", 12))
    seed = req.get("seed")
    seed = int(seed) if seed not in (None, "") else int(time.time()) % 2**31
    fmt = "png" if req.get("format") == "png" else "jpeg"
    snapback = bool(req.get("snapback", True))

    references = [_load_image(s) for s in (req.get("images") or [])]
    long_side = req.get("long_side", 2048)
    if references:
      references = [_resize_long_side(im, int(long_side)) if long_side else im for im in references]
      # the model works on a 32 px grid for references
      references = [im.resize((_round_down(im.width, 32), _round_down(im.height, 32))) for im in references]
      width, height = references[0].size
    else:
      width = _round_down(int(req.get("width") or 2048), 16)
      height = _round_down(int(req.get("height") or 2048), 16)

    ref_names = []
    for image in references:
      buffer = io.BytesIO()
      image.save(buffer, format="PNG")
      name = f"{uuid.uuid4().hex}.png"
      boundary = uuid.uuid4().hex
      body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
        "Content-Type: image/png\r\n\r\n"
      ).encode() + buffer.getvalue() + f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n".encode()
      reply = json.loads(_http("/upload/image", body, {"content-type": f"multipart/form-data; boundary={boundary}"}, timeout=60))
      ref_names.append(reply["name"])

    peak = [0.0]
    done = threading.Event()

    def sample_memory() -> None:
      while not done.is_set():
        peak[0] = max(peak[0], _gpu_memory_used_gb())
        time.sleep(0.25)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    first_request = self.served == 0
    started = time.time()
    sampler.start()
    result = self._run_graph(self._graph(prompt, ref_names, width, height, batch, steps, seed, snapback))
    seconds = time.time() - started
    done.set()
    if "error" in result:
      return {"error": result["error"], "endpoint": self.label, "gpu": self.gpu_name}
    self.served += 1
    images = [Image.open(io.BytesIO(data)).convert("RGB") for data in result["images"]]
    out_w, out_h = images[0].size
    return {
      "endpoint": self.label,
      "gpu": self.gpu_name,
      "gpu_memory_gb": self.gpu_total_gb,
      "weights": "int8 (ComfyUI)",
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
      "peak_gpu_memory_gb": peak[0],
      "peak_memory_note": "nvidia-smi memory in use (whole process, includes all loaded models)",
      "cold_start": first_request,
      "model_load_seconds": self.load_seconds if first_request and not self.restored_from_snapshot else 0,
      "restored_from_snapshot": self.restored_from_snapshot,
    }
