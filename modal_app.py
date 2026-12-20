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
  modal secret create ideogram-api API_TOKEN=[long random string, same as on the VPS]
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
# Idle time before a container shuts down: 2 s is Modal's minimum (testing phase, no
# paying for idle GPUs). New classes can route requests through _run so a request can
# ask for an immediate stop with "shutdown_after".
IDLE_SECONDS = 2

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("ideogram46-weights", create_if_missing=True)
WEIGHTS_ROOT = "/weights"

PIPELINE_REPOS = {
  "bf16": "ideogram-ai/Ideogram-4.6-dev",
  "fp8": "ideogram-ai/Ideogram-4.6-dev-fp8",
  "nf4": "ideogram-ai/Ideogram-4.6-dev-nf4",
}
TURBO_REPO = "akhaliq/Ideogram-4.6-dev-TurboTime"   # community LoRA, NON-COMMERCIAL licence
TURBO_LORA_FILE = "ideogram_4_turbotime_v1.safetensors"  # fused-QKV layout, matches Ideogram's own module names
COMFY_REPO = "ideogram-ai/Ideogram-4.6-dev-Comfy"
COMFY_FILES = [
  "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
  "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
  "vae/flux2-vae.safetensors",
]

pipeline_base = (
  modal.Image.debian_slim(python_version="3.12")
  .apt_install("git", "libgl1", "libglib2.0-0")
  .pip_install("torch>=2.11", "torchvision")
  .pip_install(f"git+https://github.com/ideogram-oss/ideogram4.6@{IDEOGRAM_COMMIT}")
  .pip_install("fastapi[standard]")
)
pipeline_image = pipeline_base.add_local_file(os.path.join(HERE, "engine.py"), "/root/engine.py")

turbo_image = (
  pipeline_base
  .apt_install("build-essential")  # C compiler for Triton / torch.compile
  .add_local_file(os.path.join(HERE, "engine.py"), "/root/engine.py")
  .add_local_file(os.path.join(HERE, "turbo_opt.py"), "/root/turbo_opt.py")
  .add_local_file(os.path.join(HERE, "snapshot_trim.py"), "/root/snapshot_trim.py")
)

fa3_image = (  # FlashAttention 3 (Hopper) from the Hugging Face kernel hub, prebuilt
  pipeline_base
  .apt_install("build-essential")
  .pip_install("kernels")
  .add_local_file(os.path.join(HERE, "engine.py"), "/root/engine.py")
  .add_local_file(os.path.join(HERE, "turbo_opt.py"), "/root/turbo_opt.py")
  .add_local_file(os.path.join(HERE, "small_wins.py"), "/root/small_wins.py")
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
  scaledown_window=IDLE_SECONDS,
)
def download(which: str = "bf16,fp8,nf4,int8") -> None:
  """Download weights into the volume. Skips the magic-prompt LoRA (not used)."""
  from huggingface_hub import hf_hub_download, snapshot_download

  token = os.environ["HF_TOKEN"]
  for name in which.split(","):
    if name == "turbo":
      print(f"Downloading {TURBO_REPO}/{TURBO_LORA_FILE} ...")
      hf_hub_download(TURBO_REPO, TURBO_LORA_FILE, local_dir=f"{WEIGHTS_ROOT}/turbo", token=token)
    elif name == "int8":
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
  scaledown_window=IDLE_SECONDS,  # also live on the deployed classes via update_autoscaler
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


def _run(engine, req: dict) -> dict:
  """Run one request. With "shutdown_after": true the container takes no further requests
  and shuts down as soon as this response is sent (instead of waiting IDLE_SECONDS)."""
  stop = bool(req.pop("shutdown_after", False))
  result = engine.run(req)
  if stop:
    try:
      import modal.experimental

      modal.experimental.stop_fetching_inputs()
      result["container_stopping"] = True
    except Exception as error:  # noqa: BLE001
      result["container_stop_error"] = f"{type(error).__name__}: {error}"
  return result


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
    from engine_comfy import ComfyEngine

    # No 2K warm-up here: it crashed ComfyUI's CUDA context during snapshot creation.
    self.engine = ComfyEngine(f"{WEIGHTS_ROOT}/int8", "h100-int8")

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


def _time_2k(engine, steps: int) -> float:
  result = engine.run({"prompt": "a lighthouse on a cliff at sunset, photo", "width": 2048,
                       "height": 2048, "steps": steps, "seed": 11})
  if "error" in result:
    raise RuntimeError(result["error"])
  return result["inference_seconds"]


@app.cls(image=turbo_image, **GPU_DEFAULTS)
class Bf16Opt:
  """bf16, 12 steps, no LoRA. Lossless speedups (mask-free fastest attention, compiled
  blocks) are applied and warmed up at 2K before the snapshot, so a restore comes back
  fully optimised. torch.compile's helper processes are closed just before the snapshot
  (stage 10, snapshot_trim.py), so they are not captured and restored every time."""

  @modal.enter(snap=True)
  def load(self) -> None:
    import time

    import torch

    import turbo_opt
    from engine import Engine, warm_up

    self.engine = Engine(f"{WEIGHTS_ROOT}/bf16", "h100-bf16-opt")
    report = {"weights_load_seconds": self.engine.load_seconds}
    report.update(turbo_opt.optimize(self.engine.pipe, lora_path=None))
    started = time.time()
    warm_up(self.engine)  # compiles at 1024, 2048 and 2K-edit shapes
    report["compile_and_warmup_seconds"] = round(time.time() - started, 1)
    report["optimized_2k_12step_seconds"] = _time_2k(self.engine, 12)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    import snapshot_trim

    report["compile_helpers"] = snapshot_trim.shutdown_compile_helpers()
    report["memory_at_snapshot"] = {k: v for k, v in snapshot_trim.memory_report().items()
                                    if k != "helpers"}
    self.engine.served = 0
    self.engine.build_report = report
    print("build report:", report)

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


@app.function(image=turbo_image, gpu=GPU, volumes={WEIGHTS_ROOT: weights}, timeout=1500,
              scaledown_window=IDLE_SECONDS)
def compare(image_b64: str, prompt: str, seed: int = 7, turbo: bool = True) -> dict:
  """One-off functional check and speed breakdown on a real photo, same seed throughout.

  Stages, each adding one change (4-step runs are for timing only, 12-step runs are the
  images to compare):
    original_4 / original_12   stock Ideogram code
    maskfree_sdpa_4            + no attention mask, PyTorch's default attention kernel
    maskfree_best_4            + fastest attention kernel measured on this GPU
    compiled_4 / optimized_12  + torch.compile of the 34 blocks
    turbo_4                    + TurboTime LoRA merged (4 steps, non-commercial LoRA)
  """
  import time

  import torch

  import turbo_opt
  from engine import Engine, warm_up

  engine = Engine(f"{WEIGHTS_ROOT}/bf16", "h100-bf16-compare")
  pipe = engine.pipe
  transformer = pipe.conditional_transformer
  torch.backends.cudnn.benchmark = True
  turbo_opt.instrument(pipe)  # per-phase timings for every stage
  req = {"prompt": prompt, "images": [image_b64], "long_side": 2048, "seed": seed}
  out: dict = {"weights_load_seconds": engine.load_seconds, "gpu": torch.cuda.get_device_name(0)}
  engine.run({**req, "steps": 1})  # CUDA warm-up so the first timing is fair
  out["original_4"] = engine.run({**req, "steps": 4})
  out["original_12"] = engine.run({**req, "steps": 12})

  turbo_opt.patch_attention(transformer)
  turbo_opt.BACKEND = "sdpa"
  out["maskfree_sdpa_4"] = engine.run({**req, "steps": 4})

  out["attention_benchmark"] = turbo_opt.pick_attention_backend()
  out["maskfree_best_4"] = engine.run({**req, "steps": 4})

  out.update(turbo_opt.compile_blocks(transformer))
  started = time.time()
  warm_up(engine)
  engine.run({**req, "steps": 1})  # this photo's exact shape
  out["compile_and_warmup_seconds"] = round(time.time() - started, 1)
  out["compiled_4"] = engine.run({**req, "steps": 4})
  out["optimized_12"] = engine.run({**req, "steps": 12})

  if turbo:
    out["turbo_merge"] = turbo_opt.merge_lora(transformer, f"{WEIGHTS_ROOT}/turbo/{TURBO_LORA_FILE}")
    out["turbo_4"] = engine.run({**req, "steps": 4})
  return out


@app.local_entrypoint()
def run_compare(image: str, prompt: str, out_dir: str = "results/compare", turbo: bool = True) -> None:
  """modal run modal_app.py::run_compare --image photo.jpg --prompt "..."
  Saves the input, every stage's output, summary.json and an index.html side-by-side page."""
  import base64
  import html
  import json
  import pathlib

  folder = pathlib.Path(out_dir)
  folder.mkdir(parents=True, exist_ok=True)
  data = pathlib.Path(image).read_bytes()
  input_name = "input" + pathlib.Path(image).suffix.lower()
  (folder / input_name).write_bytes(data)
  result = compare.remote(base64.b64encode(data).decode(), prompt, turbo=turbo)
  summary, rows = {}, []
  for key, value in result.items():
    if isinstance(value, dict) and "images" in value:
      ext = value.get("format", "jpeg").replace("jpeg", "jpg")
      (folder / f"{key}.{ext}").write_bytes(base64.b64decode(value.pop("images")[0]))
      value["file"] = f"{key}.{ext}"
      rows.append((key, value))
    summary[key] = value
  (folder / "summary.json").write_text(json.dumps(summary, indent=2))
  esc = html.escape

  def el(tag, inner="", **attrs):
    """Build one HTML element (tags assembled here to keep the source tag-free)."""
    attr = "".join(f' {k}="{esc(str(v))}"' for k, v in attrs.items())
    return "\x3c" + tag + attr + ">" + inner + "\x3c/" + tag + ">"

  def card(src, caption):
    return el("figure", "\x3c" + f'img src="{esc(src)}">' + el("figcaption", esc(caption)))

  cards = [card(input_name, "input")]
  for key, value in rows:
    if key.endswith("_12") or key == "turbo_4":
      cards.append(card(value["file"], f"{key}: {value.get('inference_seconds')} s"))
  head_row = el("tr", "".join(el("th", h) for h in ("stage", "steps", "seconds", "phases", "peak GPU GB")))
  body_rows = "".join(
    el("tr", "".join(el("td", esc(str(c))) for c in (
      k, v.get("steps"), v.get("inference_seconds"), json.dumps(v.get("phase_seconds")),
      v.get("peak_gpu_memory_gb"))))
    for k, v in rows)
  css = ("body{font-family:system-ui;margin:24px} .g{display:grid;"
         "grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px} "
         "figure img{width:100%;border:1px solid #ccc;border-radius:6px} "
         "td,th{border:1px solid #ddd;padding:4px 8px;font-size:13px} table{border-collapse:collapse}")
  extra = {k: v for k, v in summary.items() if not isinstance(v, dict) or "file" not in v}
  page = ("\x3c!doctype html>" + "\x3cmeta charset=\"utf-8\">" + el("title", "bf16 optimisation check")
          + el("style", css) + el("h1", "bf16 optimisation check")
          + el("p", el("b", "Prompt: ") + esc(prompt)) + el("div", "".join(cards), **{"class": "g"})
          + el("h2", "Timings") + el("table", head_row + body_rows)
          + el("pre", esc(json.dumps(extra, indent=2))))
  (folder / "index.html").write_text(page)
  print(json.dumps(summary, indent=2))


@app.function(image=turbo_image, gpu=GPU, volumes={WEIGHTS_ROOT: weights}, timeout=900,
              scaledown_window=IDLE_SECONDS)
def turbo_steps(image_b64: str, prompt: str, seed: int = 7, steps: str = "8,4") -> dict:
  """TurboTime at several step counts, fully optimised (same setup as compare's turbo_4):
  mask-free attention + compiled blocks, LoRA merged after compiling."""
  import time

  import turbo_opt
  from engine import Engine

  engine = Engine(f"{WEIGHTS_ROOT}/bf16", "h100-bf16-turbo")
  pipe = engine.pipe
  transformer = pipe.conditional_transformer
  turbo_opt.instrument(pipe)
  turbo_opt.patch_attention(transformer)
  turbo_opt.BACKEND = "sdpa"  # measured fastest last round (cuDNN equal, FA2 slower)
  out: dict = {"weights_load_seconds": engine.load_seconds}
  out.update(turbo_opt.compile_blocks(transformer))
  out["turbo_merge"] = turbo_opt.merge_lora(transformer, f"{WEIGHTS_ROOT}/turbo/{TURBO_LORA_FILE}")
  req = {"prompt": prompt, "images": [image_b64], "long_side": 2048, "seed": seed}
  started = time.time()
  engine.run({**req, "steps": 1})  # compile for this photo's shape
  out["compile_and_warmup_seconds"] = round(time.time() - started, 1)
  for n in (int(x) for x in steps.split(",")):
    out[f"turbo_{n}"] = engine.run({**req, "steps": n})
  return out


@app.local_entrypoint()
def run_turbo(image: str, prompt: str, out_dir: str = "results/compare", steps: str = "8,4") -> None:
  """modal run modal_app.py::run_turbo --image photo.jpg --prompt "..."
  Adds turbo_N images to the compare folder and merges their timings into summary.json
  (key turbo_N_rerun if that name already exists)."""
  import base64
  import json
  import pathlib

  folder = pathlib.Path(out_dir)
  folder.mkdir(parents=True, exist_ok=True)
  summary_path = folder / "summary.json"
  summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
  data = pathlib.Path(image).read_bytes()
  result = turbo_steps.remote(base64.b64encode(data).decode(), prompt, steps=steps)
  for key, value in result.items():
    if isinstance(value, dict) and "images" in value:
      name = key if key not in summary else f"{key}_rerun"
      ext = value.get("format", "jpeg").replace("jpeg", "jpg")
      (folder / f"{name}.{ext}").write_bytes(base64.b64decode(value.pop("images")[0]))
      value["file"] = f"{name}.{ext}"
      summary[name] = value
    else:
      summary[f"turbo_run_{key}"] = value
  summary_path.write_text(json.dumps(summary, indent=2))
  print(json.dumps(result, indent=2))


def _compile_whole(transformer, mode: str):
  """torch.compile of the whole transformer as one graph (static shapes). The no-padding
  check stays outside the compiled region, so the graph has no data-dependent branch."""
  import torch

  import turbo_opt

  inner = torch.compile(type(transformer).forward.__get__(transformer), mode=mode, dynamic=False)

  def forward(**kwargs):  # noqa: ANN003, ANN202
    segments = kwargs["segment_ids"]
    turbo_opt.MASK_FREE = bool((segments == segments[:, :1]).all())
    if mode == "reduce-overhead":
      torch.compiler.cudagraph_mark_step_begin()
    return inner(**kwargs)

  transformer.forward = forward


@app.function(image=turbo_image, gpu=GPU, volumes={WEIGHTS_ROOT: weights}, timeout=1500,
              scaledown_window=IDLE_SECONDS)
def turbo_whole(image_b64: str, prompt: str, seed: int = 7, steps: str = "4,8",
                modes: str = "default,reduce-overhead") -> dict:
  """TurboTime (merged) + mask-free attention, then whole-model compile in each mode:
  default = one fused graph; reduce-overhead = the same plus CUDA graphs."""
  import time
  import traceback

  import torch

  import turbo_opt
  from engine import Engine

  engine = Engine(f"{WEIGHTS_ROOT}/bf16", "h100-bf16-turbo-whole")
  pipe = engine.pipe
  transformer = pipe.conditional_transformer
  turbo_opt.instrument(pipe)
  turbo_opt.patch_attention(transformer)
  turbo_opt.BACKEND = "sdpa"
  out: dict = {"weights_load_seconds": engine.load_seconds,
               "turbo_merge": turbo_opt.merge_lora(transformer, f"{WEIGHTS_ROOT}/turbo/{TURBO_LORA_FILE}")}
  req = {"prompt": prompt, "images": [image_b64], "long_side": 2048, "seed": seed}
  for mode in modes.split(","):
    tag = mode.replace("-", "_")
    try:
      torch._dynamo.reset()
      _compile_whole(transformer, mode)
      started = time.time()
      engine.run({**req, "steps": 1})  # compile (and CUDA-graph warm-up)
      engine.run({**req, "steps": 2})  # CUDA graphs record on a later call
      out[f"whole_{tag}_compile_and_warmup_seconds"] = round(time.time() - started, 1)
      for n in (int(x) for x in steps.split(",")):
        out[f"whole_{tag}_{n}"] = engine.run({**req, "steps": n})
    except Exception as error:  # noqa: BLE001
      out[f"whole_{tag}_error"] = f"{type(error).__name__}: {error}"
      out[f"whole_{tag}_traceback"] = traceback.format_exc()[-3000:]
  return out


@app.local_entrypoint()
def run_whole(image: str, prompt: str, out_dir: str = "results/compare", steps: str = "4,8",
              modes: str = "default,reduce-overhead") -> None:
  """modal run modal_app.py::run_whole --image photo.jpg --prompt "..."
  Saves whole_MODE_N images into the compare folder and merges timings into summary.json."""
  import base64
  import json
  import pathlib

  folder = pathlib.Path(out_dir)
  folder.mkdir(parents=True, exist_ok=True)
  summary_path = folder / "summary.json"
  summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
  data = pathlib.Path(image).read_bytes()
  result = turbo_whole.remote(base64.b64encode(data).decode(), prompt, steps=steps, modes=modes)
  for key, value in result.items():
    if isinstance(value, dict) and "images" in value:
      ext = value.get("format", "jpeg").replace("jpeg", "jpg")
      (folder / f"{key}.{ext}").write_bytes(base64.b64decode(value.pop("images")[0]))
      value["file"] = f"{key}.{ext}"
      summary[key] = value
    else:
      summary[f"whole_run_{key}" if not key.startswith("whole_") else key] = value
  summary_path.write_text(json.dumps(summary, indent=2))
  print(json.dumps(result, indent=2))


FA3_REPO = "kernels-community/flash-attn3"


def _install_fa3():
  """Load FA3 and route turbo_opt's mask-free attention through it when BACKEND == "fa3"."""
  import torch.nn.functional as F
  from kernels import get_kernel

  import turbo_opt

  fa3 = get_kernel(FA3_REPO, version=1)  # kernels requires an explicit version
  stock = turbo_opt._attend

  def attend(q, k, v):  # (B, H, L, D) like SDPA
    if turbo_opt.BACKEND != "fa3":
      return stock(q, k, v)
    out = fa3.flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    out = out[0] if isinstance(out, (tuple, list)) else out
    return out.transpose(1, 2)

  turbo_opt._attend = attend
  return fa3, F


def _bench_attention(seq_len: int) -> dict:
  """Kernel-only timing at this request's sequence length: default SDPA, cuDNN, FA3."""
  import torch
  import torch.nn.functional as F

  import turbo_opt

  q, k, v = (torch.randn(1, 18, seq_len, 256, device="cuda", dtype=torch.bfloat16) for _ in range(3))
  reference = F.scaled_dot_product_attention(q, k, v)
  result: dict = {"seq_len": seq_len}
  saved = turbo_opt.BACKEND
  for name in ("sdpa", "cudnn", "fa3"):
    turbo_opt.BACKEND = name
    try:
      out = turbo_opt._attend(q, k, v)
      err = (out.float() - reference.float()).abs().max().item()
      for _ in range(3):
        turbo_opt._attend(q, k, v)
      start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
      torch.cuda.synchronize()
      start.record()
      for _ in range(10):
        turbo_opt._attend(q, k, v)
      end.record()
      torch.cuda.synchronize()
      ms = start.elapsed_time(end) / 10
      tflops = 4 * seq_len * seq_len * 256 * 18 / (ms / 1e3) / 1e12
      result[name] = {"ms": round(ms, 2), "tflops": round(tflops), "max_err_vs_sdpa": round(err, 4)}
    except Exception as error:  # noqa: BLE001
      result[name] = f"failed: {type(error).__name__}: {str(error)[:300]}"
  turbo_opt.BACKEND = saved
  del q, k, v, reference
  torch.cuda.empty_cache()
  return result


@app.function(image=fa3_image, gpu=GPU, volumes={WEIGHTS_ROOT: weights}, timeout=1500,
              scaledown_window=IDLE_SECONDS)
def fa3_test(image_b64: str, prompt: str, seed: int = 7) -> dict:
  """Default attention vs FlashAttention 3, same container, per-block compile throughout:
  bf16 12 steps, then TurboTime merged at 4 and 8 steps."""
  import time
  import traceback

  import torch

  import turbo_opt
  from engine import Engine

  out: dict = {}
  engine = Engine(f"{WEIGHTS_ROOT}/bf16", "h100-bf16-fa3")
  pipe = engine.pipe
  transformer = pipe.conditional_transformer
  turbo_opt.instrument(pipe)
  turbo_opt.patch_attention(transformer)
  try:
    fa3, _ = _install_fa3()
    out["fa3_kernel"] = getattr(fa3, "__name__", str(fa3))
  except Exception as error:  # noqa: BLE001
    out["fa3_load_error"] = f"{type(error).__name__}: {error}"
    out["fa3_load_traceback"] = traceback.format_exc()[-3000:]
  out["torch"] = str(torch.__version__)  # plain str: TorchVersion needs torch to unpickle locally
  turbo_opt.compile_blocks(transformer)
  req = {"prompt": prompt, "images": [image_b64], "long_side": 2048, "seed": seed}
  out["weights_load_seconds"] = engine.load_seconds

  def stage(backend: str, steps: int, key: str) -> None:
    turbo_opt.BACKEND = backend
    try:
      started = time.time()
      engine.run({**req, "steps": 1})  # (re)compile for this backend and shape
      out[f"{key}_warmup_seconds"] = round(time.time() - started, 1)
      out[key] = engine.run({**req, "steps": steps})
    except Exception as error:  # noqa: BLE001
      out[f"{key}_error"] = f"{type(error).__name__}: {error}"
      out[f"{key}_traceback"] = traceback.format_exc()[-3000:]

  # Sequence length of this request, for the kernel benchmark.
  seen = {}
  original = transformer.forward

  def spy(**kwargs):  # noqa: ANN003, ANN202
    seen["L"] = int(kwargs["segment_ids"].shape[1])
    return original(**kwargs)

  transformer.forward = spy
  stage("sdpa", 12, "sdpa_12")
  transformer.forward = original
  out["attention_kernels"] = _bench_attention(seen.get("L", 21760))
  if "fa3_load_error" not in out:
    stage("fa3", 12, "fa3_12")
  out["turbo_merge"] = turbo_opt.merge_lora(transformer, f"{WEIGHTS_ROOT}/turbo/{TURBO_LORA_FILE}")
  for backend in (("fa3", "sdpa") if "fa3_load_error" not in out else ("sdpa",)):
    for steps in (4, 8):
      stage(backend, steps, f"{backend}_turbo_{steps}")
  return out


@app.local_entrypoint()
def run_fa3(image: str, prompt: str, out_dir: str = "results/fa3") -> None:
  """modal run modal_app.py::run_fa3 --image photo.jpg --prompt "..."
  Saves each stage's image, summary.json, and pixel differences between matching stages."""
  import base64
  import io
  import json
  import pathlib

  import numpy as np
  from PIL import Image

  folder = pathlib.Path(out_dir)
  folder.mkdir(parents=True, exist_ok=True)
  data = pathlib.Path(image).read_bytes()
  result = fa3_test.remote(base64.b64encode(data).decode(), prompt)
  pixels = {}
  for key, value in result.items():
    if isinstance(value, dict) and "images" in value:
      raw = base64.b64decode(value.pop("images")[0])
      ext = value.get("format", "jpeg").replace("jpeg", "jpg")
      (folder / f"{key}.{ext}").write_bytes(raw)
      value["file"] = f"{key}.{ext}"
      pixels[key] = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).astype(np.int16)
  diffs = {}
  for a, b in (("sdpa_12", "fa3_12"), ("sdpa_turbo_4", "fa3_turbo_4"), ("sdpa_turbo_8", "fa3_turbo_8")):
    if a in pixels and b in pixels and pixels[a].shape == pixels[b].shape:
      d = np.abs(pixels[a] - pixels[b])
      diffs[f"{a}_vs_{b}"] = {"mean": round(float(d.mean()), 3), "max": int(d.max()),
                              "identical": bool((d == 0).all())}
  result["pixel_diffs"] = diffs
  (folder / "summary.json").write_text(json.dumps(result, indent=2))
  print(json.dumps(result, indent=2))


@app.function(image=fa3_image, gpu=GPU, volumes={WEIGHTS_ROOT: weights}, timeout=1800,
              scaledown_window=IDLE_SECONDS)
def lossless_test(image_b64: str, prompt: str, seed: int = 7, fa3: bool = True, reps: int = 2) -> dict:
  """Each lossless trick timed on its own and combined, one container, per-block compile,
  mask-free attention throughout. Every timed stage gets a 1-step warm-up, then `reps`
  timed runs (the fastest is reported as inference_seconds, all in rep_seconds)."""
  import time
  import traceback

  import torch

  import small_wins
  import turbo_opt
  from engine import Engine

  out: dict = {}
  engine = Engine(f"{WEIGHTS_ROOT}/bf16", "h100-bf16-lossless")
  pipe = engine.pipe
  transformer = pipe.conditional_transformer
  turbo_opt.instrument(pipe)
  small_wins.install(pipe)          # before patch_attention, so its wrapper calls the new forward
  turbo_opt.patch_attention(transformer)
  have_fa3 = False
  if fa3:
    try:
      _install_fa3()
      have_fa3 = True
    except Exception as error:  # noqa: BLE001
      out["fa3_load_error"] = f"{type(error).__name__}: {error}"
  turbo_opt.compile_blocks(transformer)
  out["torch"] = str(torch.__version__)  # plain str: TorchVersion needs torch to unpickle locally
  out["weights_load_seconds"] = engine.load_seconds
  req = {"prompt": prompt, "images": [image_b64], "long_side": 2048, "seed": seed}

  def stage(key: str, steps: int, cache: bool, skip: bool, backend: str) -> None:
    small_wins.CACHE, small_wins.SKIP_LAST = cache, skip
    turbo_opt.BACKEND = backend
    small_wins.clear()
    try:
      started = time.time()
      engine.run({**req, "steps": 1})
      out[f"{key}_warmup_seconds"] = round(time.time() - started, 1)
      runs = [engine.run({**req, "steps": steps}) for _ in range(max(1, reps))]
      best = min(runs, key=lambda r: r.get("inference_seconds", 1e9))
      best["rep_seconds"] = [r.get("inference_seconds") for r in runs]
      best["config"] = {"cache": cache, "skip_last": skip, "attention": backend}
      for r in runs:
        if r is not best:
          r.pop("images", None)
      out[key] = best
    except Exception as error:  # noqa: BLE001
      out[f"{key}_error"] = f"{type(error).__name__}: {error}"
      out[f"{key}_traceback"] = traceback.format_exc()[-3000:]

  stage("base_12", 12, False, False, "sdpa")
  stage("cache_12", 12, True, False, "sdpa")
  stage("skiplast_12", 12, False, True, "sdpa")
  stage("cache_skiplast_12", 12, True, True, "sdpa")
  best = "fa3" if have_fa3 else "sdpa"
  if have_fa3:
    stage("fa3_12", 12, False, False, "fa3")
    stage("all_12", 12, True, True, "fa3")
  out["turbo_merge"] = turbo_opt.merge_lora(transformer, f"{WEIGHTS_ROOT}/turbo/{TURBO_LORA_FILE}")
  for steps in (4, 8):
    stage(f"base_turbo_{steps}", steps, False, False, "sdpa")
    stage(f"all_turbo_{steps}", steps, True, True, best)
  small_wins.CACHE = small_wins.SKIP_LAST = False
  return out


@app.local_entrypoint()
def run_lossless(image: str, prompt: str, out_dir: str = "results/lossless", fa3: bool = True,
                 reps: int = 2) -> None:
  """modal run modal_app.py::run_lossless --image photo.jpg --prompt "..."
  Saves each stage's image, summary.json, and pixel differences against the matching base."""
  import base64
  import io
  import json
  import pathlib

  import numpy as np
  from PIL import Image

  folder = pathlib.Path(out_dir)
  folder.mkdir(parents=True, exist_ok=True)
  data = pathlib.Path(image).read_bytes()
  result = lossless_test.remote(base64.b64encode(data).decode(), prompt, fa3=fa3, reps=reps)
  pixels = {}
  for key, value in result.items():
    if isinstance(value, dict) and "images" in value:
      raw = base64.b64decode(value.pop("images")[0])
      ext = value.get("format", "jpeg").replace("jpeg", "jpg")
      (folder / f"{key}.{ext}").write_bytes(raw)
      value["file"] = f"{key}.{ext}"
      pixels[key] = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).astype(np.int16)
  diffs, speed = {}, {}
  for key in pixels:
    base = "base_12" if key.endswith("_12") else ("base_turbo_4" if key.endswith("_4") else "base_turbo_8")
    if key != base and base in pixels and pixels[key].shape == pixels[base].shape:
      d = np.abs(pixels[key] - pixels[base])
      diffs[f"{key}_vs_{base}"] = {"mean": round(float(d.mean()), 3), "max": int(d.max()),
                                   "identical": bool((d == 0).all())}
      t0, t1 = result[base]["inference_seconds"], result[key]["inference_seconds"]
      speed[f"{key}_vs_{base}"] = {"seconds": [t0, t1], "saved": round(t0 - t1, 3),
                                   "percent": round(100 * (t0 - t1) / t0, 1)}
  result["pixel_diffs"] = diffs
  result["speed_vs_base"] = speed
  (folder / "summary.json").write_text(json.dumps(result, indent=2))
  print(json.dumps(result, indent=2))


TARGETS = {
  "h100-bf16": (Bf16, "bf16, full precision (reference)"),
  "h100-fp8": (Fp8, "fp8, weight-only (Ideogram code)"),
  "h100-int8": (Int8, "int8 (ComfyUI)"),
  "h100-nf4": (Nf4, "nf4, 4-bit (Ideogram code)"),
  "h100-bf16-opt": (Bf16Opt, "bf16, 12 steps, optimised (fast attention + compiled)"),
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
def coldstart(targets: str = "h100-bf16,h100-fp8,h100-nf4,h100-int8", repeat: int = 1) -> None:
  """Time requests end to end (container start included) per target, 2048 px text-to-image.
  Stop the app's containers first (modal container stop -y ...) so the first call is cold;
  with --repeat 2 the second call shows warm speed."""
  import json
  import time

  for target in targets.split(","):
    deployed = modal.Cls.from_name(APP_NAME, TARGETS[target][0].__name__)  # the deployed app, not a temporary copy
    for attempt in range(repeat):
      req = {"prompt": "a street poster that says HELLO SITRA in bold red letters, photo",
             "width": 2048, "height": 2048, "seed": int(time.time())}  # new seed: no cache hit
      started = time.time()
      result = deployed().run.remote(req)
      total = time.time() - started
      result.pop("images", None)
      ready = result.get("container_ready_unix") or 0
      begun = result.get("request_start_unix") or 0
      print(f"{target} #{attempt + 1}: end_to_end={total:.1f}s "
            f"until_container_ready={ready - started:.1f}s "   # finding a machine + snapshot restore
            f"ready_to_request={begun - ready:.1f}s "
            f"inference={result.get('inference_seconds')}s steps={result.get('steps')} "
            f"peak_gpu_gb={result.get('peak_gpu_memory_gb')} gpu={result.get('gpu')} "
            f"phases={result.get('phase_seconds')} error={result.get('error')}")
      if result.get("build_report"):
        print(f"{target} build_report: {json.dumps(result['build_report'])}")
