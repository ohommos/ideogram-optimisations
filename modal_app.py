"""Ideogram 4.6 Dev quality-test endpoints on Modal: four precisions, all on H100 80 GB.

  bf16  full precision        (Ideogram's own pipeline)
  fp8   weight-only fp8       (Ideogram's own pipeline)
  nf4   4-bit bitsandbytes    (Ideogram's own pipeline)
  int8  int8 convrot          (ComfyUI, official Ideogram 4.6 graph)

Magic prompt off, no LoRA, 12 steps, same seed handling everywhere.

Only GPU work runs on Modal. The tester page runs on the VPS (tester_server.py) and calls
the four `generate` HTTPS endpoints below with a shared token.

One-time setup (from this folder):
  modal secret create huggingface HF_TOKEN=hf_...          # token that accepted the Ideogram licenses
  modal secret create ideogram-api API_TOKEN=<long random string, same as on the VPS>
  modal run modal_app.py::download                          # fills the weights volume, CPU only
  modal deploy modal_app.py

The deploy prints one `generate` URL per variant. POST JSON {"token": ..., "prompt": ...}.
"""

from __future__ import annotations

import os

import modal

APP_NAME = "ideogram46-test"
IDEOGRAM_COMMIT = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
COMFY_COMMIT = "aedb322f9891a5360c6bbca79790f03b40c0b40f"
HERE = os.path.dirname(os.path.abspath(__file__))
GPU = "H100"

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("ideogram46-weights", create_if_missing=True)
WEIGHTS_ROOT = "/weights"

PIPELINE_REPOS = {
  "bf16": "ideogram-ai/Ideogram-4.6-dev",
  "fp8": "ideogram-ai/Ideogram-4.6-dev-fp8",
  "nf4": "ideogram-ai/Ideogram-4.6-dev-nf4",
}
COMFY_REPO = "ideogram-ai/Ideogram-4.6-dev-Comfy"
COMFY_FILES = [
  "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
  "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
  "vae/flux2-vae.safetensors",
]

pipeline_image = (
  modal.Image.debian_slim(python_version="3.12")
  .apt_install("git", "libgl1", "libglib2.0-0")
  .pip_install("torch>=2.11", "torchvision")
  .pip_install(f"git+https://github.com/ideogram-oss/ideogram4.6@{IDEOGRAM_COMMIT}")
  .pip_install("fastapi[standard]")
  .add_local_file(os.path.join(HERE, "engine.py"), "/root/engine.py")
)

comfy_image = (
  modal.Image.debian_slim(python_version="3.12")
  .apt_install("git", "libgl1", "libglib2.0-0")
  .run_commands(
    "git clone https://github.com/Comfy-Org/ComfyUI /opt/ComfyUI",
    f"cd /opt/ComfyUI && git checkout {COMFY_COMMIT}",
  )
  .pip_install("torch>=2.11", "torchvision", "torchaudio")
  .run_commands("pip install -r /opt/ComfyUI/requirements.txt")
  .pip_install("fastapi[standard]")
  .add_local_file(os.path.join(HERE, "engine.py"), "/root/engine.py")
  .add_local_file(os.path.join(HERE, "engine_comfy.py"), "/root/engine_comfy.py")
)

download_image = modal.Image.debian_slim(python_version="3.12").pip_install(
  "huggingface_hub[hf_xet]>=0.26"
)


@app.function(
  image=download_image,
  volumes={WEIGHTS_ROOT: weights},
  secrets=[modal.Secret.from_name("huggingface")],
  timeout=3 * 3600,
)
def download(which: str = "bf16,fp8,nf4,int8") -> None:
  """Download weights into the volume. Skips the magic-prompt LoRA (not used)."""
  from huggingface_hub import hf_hub_download, snapshot_download

  token = os.environ["HF_TOKEN"]
  for name in which.split(","):
    if name == "int8":
      for path in COMFY_FILES:
        print(f"Downloading {COMFY_REPO}/{path} ...")
        hf_hub_download(COMFY_REPO, path, local_dir=f"{WEIGHTS_ROOT}/int8", token=token)
    else:
      repo = PIPELINE_REPOS[name]
      print(f"Downloading {repo} ...")
      snapshot_download(
        repo_id=repo,
        local_dir=f"{WEIGHTS_ROOT}/{name}",
        ignore_patterns=["magic_prompt_lora/*", "*.md", "assets/*"],
        token=token,
      )
    weights.commit()
    print(f"Done: {name}")


GPU_DEFAULTS = dict(
  gpu=GPU,
  volumes={WEIGHTS_ROOT: weights},
  timeout=900,
  scaledown_window=180,
  max_containers=1,
  # API_TOKEN: shared with the tester server on the VPS; every request must carry it.
  secrets=[modal.Secret.from_name("ideogram-api")],
  # Snapshot the container after the model is loaded on the GPU (Modal GPU memory
  # snapshots, alpha). Later cold starts restore that state instead of reloading weights.
  enable_memory_snapshot=True,
  experimental_options={"enable_gpu_snapshot": True},
)


def _authorized_run(engine, req: dict) -> dict:
  """HTTPS endpoint body. The caller (the tester server on the VPS) sends the shared
  token in the JSON body as "token"; anything else is refused before touching the GPU."""
  import hmac

  token = str(req.pop("token", ""))
  if not hmac.compare_digest(token, os.environ["API_TOKEN"]):
    return {"error": "unauthorized"}
  return engine.run(req)


@app.cls(image=pipeline_image, **GPU_DEFAULTS)
class Bf16:
  @modal.enter(snap=True)
  def load(self) -> None:
    from engine import Engine, warm_up

    self.engine = Engine(f"{WEIGHTS_ROOT}/bf16", "h100-bf16")
    warm_up(self.engine)

  @modal.enter(snap=False)
  def restored(self) -> None:
    import time

    self.engine.container_ready_unix = time.time()

  @modal.fastapi_endpoint(method="POST")
  def generate(self, req: dict) -> dict:
    return _authorized_run(self.engine, req)

  @modal.method()
  def run(self, req: dict) -> dict:
    return self.engine.run(req)


@app.cls(image=pipeline_image, **GPU_DEFAULTS)
class Fp8:
  @modal.enter(snap=True)
  def load(self) -> None:
    from engine import Engine, warm_up

    self.engine = Engine(f"{WEIGHTS_ROOT}/fp8", "h100-fp8")
    warm_up(self.engine)

  @modal.enter(snap=False)
  def restored(self) -> None:
    import time

    self.engine.container_ready_unix = time.time()

  @modal.fastapi_endpoint(method="POST")
  def generate(self, req: dict) -> dict:
    return _authorized_run(self.engine, req)

  @modal.method()
  def run(self, req: dict) -> dict:
    return self.engine.run(req)


@app.cls(image=pipeline_image, **GPU_DEFAULTS)
class Nf4:
  @modal.enter(snap=True)
  def load(self) -> None:
    from engine import Engine, warm_up

    self.engine = Engine(f"{WEIGHTS_ROOT}/nf4", "h100-nf4")
    warm_up(self.engine)

  @modal.enter(snap=False)
  def restored(self) -> None:
    import time

    self.engine.container_ready_unix = time.time()

  @modal.fastapi_endpoint(method="POST")
  def generate(self, req: dict) -> dict:
    return _authorized_run(self.engine, req)

  @modal.method()
  def run(self, req: dict) -> dict:
    return self.engine.run(req)


@app.cls(image=comfy_image, **GPU_DEFAULTS)
class Int8:
  @modal.enter(snap=True)
  def load(self) -> None:
    from engine import warm_up
    from engine_comfy import ComfyEngine

    self.engine = ComfyEngine(f"{WEIGHTS_ROOT}/int8", "h100-int8")
    warm_up(self.engine)

  @modal.enter(snap=False)
  def restored(self) -> None:
    import time

    self.engine.container_ready_unix = time.time()

  @modal.fastapi_endpoint(method="POST")
  def generate(self, req: dict) -> dict:
    return _authorized_run(self.engine, req)

  @modal.method()
  def run(self, req: dict) -> dict:
    return self.engine.run(req)


TARGETS = {
  "h100-bf16": (Bf16, "bf16, full precision (reference)"),
  "h100-fp8": (Fp8, "fp8, weight-only (Ideogram code)"),
  "h100-int8": (Int8, "int8 (ComfyUI)"),
  "h100-nf4": (Nf4, "nf4, 4-bit (Ideogram code)"),
}


@app.local_entrypoint()
def smoke(target: str = "h100-bf16", size: int = 1024, image_url: str = "") -> None:
  """Quick check without the web page: modal run modal_app.py::smoke --target h100-int8"""
  req = {
    "prompt": "a street poster that says HELLO SITRA in bold red letters, photo",
    "width": size,
    "height": size,
    "seed": 1,
  }
  if image_url:
    req = {"prompt": "make the suit bright red, keep everything else the same",
           "images": [image_url], "long_side": size, "seed": 1}
  for attempt in ("first", "second"):
    result = TARGETS[target][0]().run.remote(req)
    result.pop("images", None)
    print(attempt, result)


@app.local_entrypoint()
def coldstart(targets: str = "h100-bf16,h100-fp8,h100-nf4,h100-int8") -> None:
  """Time one request end to end (container start included) per target, 2048 px text-to-image.
  Stop the app's containers first (modal container stop ...) so each call is a cold start."""
  import time

  req = {"prompt": "a street poster that says HELLO SITRA in bold red letters, photo",
         "width": 2048, "height": 2048, "seed": int(time.time())}  # 2K; new seed: no ComfyUI cache hit
  for target in targets.split(","):
    started = time.time()
    deployed = modal.Cls.from_name(APP_NAME, TARGETS[target][0].__name__)  # the deployed app, not a temporary copy
    result = deployed().run.remote(req)
    total = time.time() - started
    result.pop("images", None)
    ready = result.get("container_ready_unix") or 0
    begun = result.get("request_start_unix") or 0
    print(f"{target}: end_to_end={total:.1f}s "
          f"until_container_ready={ready - started:.1f}s "   # finding a machine + snapshot restore
          f"ready_to_request={begun - ready:.1f}s "
          f"inference={result.get('inference_seconds')}s "
          f"model_load={result.get('model_load_seconds')}s error={result.get('error')}")
