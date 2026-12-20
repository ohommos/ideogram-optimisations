"""Stage 13: lossless bf16 text encoder on a Modal CPU container (no GPU).

Separate Modal app (ideogram46-cpu-encoder); the live app is untouched. One function:

  1. reports the CPU model and whether it has AMX (amx_bf16) / AVX-512 BF16, the hardware
     that makes bf16 matrix maths fast on a CPU;
  2. loads Qwen3-VL's language model in bf16 (vision tower dropped, like split_text.py) from
     the weights volume;
  3. encodes the Sitra-style prompts from encoder_probe.py (same chat wrapper and taps as
     Ideogram), twice, timing every prompt on the second pass, and reports latency by prompt
     length plus load time.

Same bf16 maths as the GPU, only kernel rounding differs. Costs a few cents: Modal bills
CPU per physical core and memory per GiB, no GPU.

  modal run cpu_encoder_app.py --cores 8
  modal run cpu_encoder_app.py --cores 16
Results go to results/stage-13/cpu-<cores>.json.
"""

from __future__ import annotations

import os

import modal

APP_NAME = "ideogram46-cpu-encoder"
IDEOGRAM_COMMIT = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
WEIGHTS_ROOT = "/weights"
HERE = os.path.dirname(os.path.abspath(__file__))

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("ideogram46-weights")
image = (
  modal.Image.debian_slim(python_version="3.12")
  .apt_install("git")
  .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
  .pip_install(f"git+https://github.com/ideogram-oss/ideogram4.6@{IDEOGRAM_COMMIT}")
)
for _name in ("split_text.py", "encoder_probe.py"):
  image = image.add_local_file(os.path.join(HERE, _name), f"/root/{_name}")


def _cpu_info() -> dict:
  info: dict = {"logical_cpus_visible": os.cpu_count()}
  try:
    text = open("/proc/cpuinfo").read()
    model = next((l.split(":", 1)[1].strip() for l in text.splitlines() if l.startswith("model name")), "")
    flags = set(next((l.split(":", 1)[1].split() for l in text.splitlines() if l.startswith("flags")), []))
    info.update(model=model, amx_bf16="amx_bf16" in flags, amx_tile="amx_tile" in flags,
                avx512_bf16="avx512_bf16" in flags, avx512f="avx512f" in flags)
  except OSError as error:
    info["error"] = str(error)
  try:
    info["affinity_cpus"] = len(os.sched_getaffinity(0))
  except AttributeError:
    pass
  # Modal's gVisor sandbox hides /proc/cpuinfo (model "unknown", no flags), so also ask
  # CPUID through torch's cpuinfo bindings.
  try:
    import torch
    c = torch.cpu
    info["cpuid"] = {
      "capability": torch.backends.cpu.get_cpu_capability(),
      "avx512": c._is_avx512_supported(),
      "avx512_bf16": c._is_avx512_bf16_supported(),
      "amx_tile": c._is_amx_tile_supported(),
      "amx_fp16": c._is_amx_fp16_supported(),
    }
  except Exception as error:  # noqa: BLE001
    info["cpuid_error"] = f"{type(error).__name__}: {error}"
  return info


def _run(cores: float, passes: int) -> dict:
  import time

  import torch
  from transformers import AutoModel, AutoTokenizer

  import encoder_probe
  import split_text

  out: dict = {"cpu": _cpu_info(), "cores_requested": cores, "torch": str(torch.__version__)}
  threads = max(1, int(round(cores)))  # one thread per physical core
  torch.set_num_threads(threads)
  out["threads"] = threads
  out["onednn_isa"] = os.environ.get("ONEDNN_MAX_CPU_ISA", "default")
  print(out, flush=True)

  started = time.time()
  root = f"{WEIGHTS_ROOT}/bf16"
  tok = AutoTokenizer.from_pretrained(f"{root}/tokenizer")
  model = AutoModel.from_pretrained(f"{root}/text_encoder", torch_dtype=torch.bfloat16)
  out["vision_params_dropped"] = split_text.drop_vision(model)
  model.eval()
  out["load_seconds"] = round(time.time() - started, 1)
  print("loaded in", out["load_seconds"], "s", flush=True)

  rows = []
  for p in range(passes):
    for prompt in encoder_probe.PROMPTS:
      t0 = time.time()
      feats = split_text.encode(model, tok, prompt, has_images=True)
      dt = time.time() - t0
      if p == passes - 1:
        rows.append({"tokens": int(feats.shape[0]), "seconds": round(dt, 3)})
    print(f"pass {p + 1}: {sum(r['seconds'] for r in rows) if rows else '-'}", flush=True)
  rows.sort(key=lambda r: r["tokens"])
  out["per_prompt"] = rows
  secs = sorted(r["seconds"] for r in rows)
  out["median_seconds"] = secs[len(secs) // 2]
  short = [r["seconds"] for r in rows if r["tokens"] <= 25]
  long = [r["seconds"] for r in rows if r["tokens"] > 40]
  out["mean_seconds_le25_tokens"] = round(sum(short) / max(1, len(short)), 3)
  out["mean_seconds_gt40_tokens"] = round(sum(long) / max(1, len(long)), 3)
  return out


@app.function(image=image, cpu=8.0, memory=40 * 1024, volumes={WEIGHTS_ROOT: weights},
              timeout=1800, scaledown_window=2)
def encode_cpu8(passes: int = 2) -> dict:
  return _run(8.0, passes)


@app.function(image=image, cpu=16.0, memory=40 * 1024, volumes={WEIGHTS_ROOT: weights},
              timeout=1800, scaledown_window=2)
def encode_cpu16(passes: int = 2) -> dict:
  return _run(16.0, passes)


@app.function(image=image, cpu=1.0, memory=1024, timeout=120, scaledown_window=2)
def cpu_info() -> dict:
  return _cpu_info()


@app.local_entrypoint()
def main(cores: int = 8, passes: int = 2, probe_only: bool = False,
         out_dir: str = "results/stage-13") -> None:
  import json
  import pathlib

  folder = pathlib.Path(out_dir)
  folder.mkdir(parents=True, exist_ok=True)
  if probe_only:
    infos = [cpu_info.remote() for _ in range(3)]  # 3 containers: hardware can vary per host
    print(json.dumps(infos, indent=1))
    (folder / "cpu-info.json").write_text(json.dumps(infos, indent=2))
    return
  fn = encode_cpu16 if cores >= 16 else encode_cpu8
  result = fn.remote(passes)
  print(json.dumps({k: v for k, v in result.items() if k != "per_prompt"}, indent=1))
  for r in result["per_prompt"]:
    print(r)
  (folder / f"cpu-{cores}.json").write_text(json.dumps(result, indent=2))
