"""bf16 + TurboTime speedups for Ideogram 4.6 Dev (Ideogram's own pipeline).

Everything here keeps the model's math the same (up to floating-point rounding), except
the Turbo LoRA itself, which is a deliberate quality/speed trade (4 steps instead of 12).

1. merge_lora: folds the TurboTime LoRA into the bf16 weights once, before the snapshot,
   so inference has no LoRA overhead.
2. Mask-free attention: the stock code builds a full (L x L) boolean mask in every one of
   the 34 layers. For a normal request every token belongs to one sample, so that mask is
   all True; with no mask PyTorch can use FlashAttention / cuDNN kernels instead of the
   slow masked path. When a request really has padding, the original masked path runs.
3. pick_attention_backend: times FlashAttention (FA2, or FA3 where this PyTorch offers it),
   cuDNN attention and default SDPA at a 2K-sized sequence and keeps the fastest one that
   matches the reference output.
4. compile_blocks: torch.compile on each transformer block (one compiled graph reused by
   all 34 blocks, dynamic shapes so new prompt lengths / image sizes don't recompile).
   This fuses RMSNorm, modulation, tanh gates, SiLU and RoPE into fewer kernels.
5. instrument: per-phase timings (text encoder, denoise, VAE decode) for the report.
"""

from __future__ import annotations

import re
import time
from typing import Any

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------
# LoRA merge
# ----------------------------------------------------------------------------------------

_SUFFIXES = (
  (".lora_A.default.weight", "A"), (".lora_B.default.weight", "B"),
  (".lora_A.weight", "A"), (".lora_B.weight", "B"),
  (".lora_down.weight", "A"), (".lora_up.weight", "B"),
  (".alpha", "alpha"),
)
_PREFIXES = (
  "base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.",
  "unet.", "model.",
)
# Diffusers-style split projections -> (native module, slice index into fused qkv or None).
_ALIASES = {
  "attn.to_q": ("attention.qkv", 0), "attn.to_k": ("attention.qkv", 1),
  "attn.to_v": ("attention.qkv", 2), "attn.to_out.0": ("attention.o", None),
  "attention.to_q": ("attention.qkv", 0), "attention.to_k": ("attention.qkv", 1),
  "attention.to_v": ("attention.qkv", 2), "attention.to_out.0": ("attention.o", None),
  "attention.q": ("attention.qkv", 0), "attention.k": ("attention.qkv", 1),
  "attention.v": ("attention.qkv", 2),
}


def _split_key(key: str) -> tuple[str, str] | None:
  for suffix, kind in _SUFFIXES:
    if key.endswith(suffix):
      return key[: -len(suffix)], kind
  return None


def resolve_module(name: str, linear_names: set[str]) -> tuple[str, int | None] | None:
  """Map a LoRA module name to (native nn.Linear name, qkv slice or None)."""
  for prefix in _PREFIXES:
    if name.startswith(prefix):
      name = name[len(prefix):]
      break
  if name in linear_names:
    return name, None
  # kohya style: lora_unet_layers_0_attention_qkv
  flat = re.sub(r"^lora_(unet|transformer|te)_", "", name)
  by_flat = {n.replace(".", "_"): n for n in linear_names}
  if flat in by_flat:
    return by_flat[flat], None
  match = re.match(r"^(layers\.\d+)\.(.+)$", name)
  if match and match.group(2) in _ALIASES:
    target, part = _ALIASES[match.group(2)]
    full = f"{match.group(1)}.{target}"
    if full in linear_names:
      return full, part
  return None


def read_lora(path: str) -> dict[str, dict[str, torch.Tensor]]:
  from safetensors.torch import load_file

  modules: dict[str, dict[str, torch.Tensor]] = {}
  unknown = []
  for key, tensor in load_file(path, device="cpu").items():
    split = _split_key(key)
    if split is None:
      unknown.append(key)
      continue
    modules.setdefault(split[0], {})[split[1]] = tensor
  if unknown:
    raise ValueError(f"unrecognised LoRA keys (first 5): {unknown[:5]}")
  return modules


@torch.no_grad()
def merge_lora(transformer: torch.nn.Module, path: str, strength: float = 1.0) -> dict[str, Any]:
  """W += strength * (alpha / rank) * B @ A, computed in fp32 on the weight's device.
  Strict: every LoRA module must map to a native Linear with matching shapes."""
  linears = {n: m for n, m in transformer.named_modules() if isinstance(m, torch.nn.Linear)}
  modules = read_lora(path)
  unmatched, merged = [], 0
  for name, parts in modules.items():
    resolved = resolve_module(name, set(linears))
    if resolved is None or "A" not in parts or "B" not in parts:
      unmatched.append(name)
      continue
    target, part = resolved
    weight = linears[target].weight
    a = parts["A"].to(weight.device, torch.float32)
    b = parts["B"].to(weight.device, torch.float32)
    rank = a.shape[0]
    scale = strength * (float(parts["alpha"]) / rank if "alpha" in parts else 1.0)
    delta = (b @ a) * scale
    if part is None:
      rows = slice(0, weight.shape[0])
    else:
      third = weight.shape[0] // 3
      rows = slice(part * third, (part + 1) * third)
    if tuple(delta.shape) != tuple(weight[rows].shape):
      raise ValueError(f"shape mismatch for {name} -> {target}: {tuple(delta.shape)} vs {tuple(weight[rows].shape)}")
    weight[rows] = (weight[rows].float() + delta).to(weight.dtype)
    merged += 1
  if unmatched:
    raise ValueError(f"{len(unmatched)} LoRA modules did not map to the model (first 5): {unmatched[:5]}")
  return {"lora_modules_merged": merged, "lora_file": path.rsplit("/", 1)[-1], "strength": strength}


# ----------------------------------------------------------------------------------------
# Attention
# ----------------------------------------------------------------------------------------

BACKEND = "sdpa"   # chosen by pick_attention_backend
MASK_FREE = True   # set per transformer call by the wrapper in patch_attention


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  if BACKEND == "flash":
    return torch.ops.aten._scaled_dot_product_flash_attention(q, k, v)[0]
  if BACKEND == "cudnn":
    return torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, False)[0]
  return F.scaled_dot_product_attention(q, k, v)


_ROPE = None  # ideogram4's _apply_rotary_pos_emb, bound in patch_attention


def _fast_attention_forward(self, x, segment_ids, cos, sin):  # noqa: ANN001
  batch_size, seq_len, _ = x.shape
  qkv = self.qkv(x).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
  q, k, v = qkv.unbind(dim=2)
  q = self.norm_q(q).transpose(1, 2)
  k = self.norm_k(k).transpose(1, 2)
  v = v.transpose(1, 2)
  q, k = _ROPE(q, k, cos, sin)
  if MASK_FREE:
    out = _attend(q, k, v)
  else:  # padded / packed batch: original masked attention
    attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
  out = out.transpose(1, 2).reshape(batch_size, seq_len, self.hidden_size)
  return self.o(out)


def patch_attention(transformer: torch.nn.Module) -> None:
  global _ROPE
  from ideogram4 import modeling_ideogram4_6 as modeling

  _ROPE = modeling._apply_rotary_pos_emb
  modeling.Ideogram4_6Attention.forward = _fast_attention_forward
  original = transformer.forward

  def forward(**kwargs):  # noqa: ANN003, ANN202
    global MASK_FREE
    segments = kwargs["segment_ids"]
    # One segment per row (no padding) -> the block-diagonal mask is all True.
    MASK_FREE = bool((segments == segments[:, :1]).all())
    return original(**kwargs)

  transformer.forward = forward


def pick_attention_backend(seq_len: int = 16640, heads: int = 18, head_dim: int = 256) -> dict[str, Any]:
  """Time each available kernel on a 2K-sized sequence; keep the fastest correct one."""
  global BACKEND
  if not torch.cuda.is_available():
    BACKEND = "sdpa"
    return {"attention_backend": "sdpa (no GPU)"}
  shape = (1, heads, seq_len, head_dim)
  q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
  reference = F.scaled_dot_product_attention(q, k, v)
  timings: dict[str, float | str] = {}

  def bench(name: str) -> None:
    global BACKEND
    BACKEND = "flash" if name.startswith("flash") else name
    try:
      out = _attend(q, k, v)
      error = (out.float() - reference.float()).abs().max().item()
      if error > 3e-2:
        timings[name] = f"wrong output (max err {error:.3g})"
        return
      for _ in range(2):
        _attend(q, k, v)
      torch.cuda.synchronize()
      start = torch.cuda.Event(enable_timing=True)
      end = torch.cuda.Event(enable_timing=True)
      start.record()
      for _ in range(5):
        _attend(q, k, v)
      end.record()
      torch.cuda.synchronize()
      timings[name] = round(start.elapsed_time(end) / 5, 2)
    except Exception as error:  # noqa: BLE001
      timings[name] = f"unavailable ({type(error).__name__})"

  for name in ("sdpa", "flash", "cudnn"):
    bench(name)
  fa3_active = False
  activate = getattr(torch.nn.attention, "activate_flash_attention_impl", None)
  if activate is not None:
    try:
      activate("FA3")
      fa3_active = True
      bench("flash_fa3")
    except Exception as error:  # noqa: BLE001
      timings["flash_fa3"] = f"unavailable ({type(error).__name__})"
  numeric = {n: t for n, t in timings.items() if isinstance(t, float)}
  best = min(numeric, key=numeric.get) if numeric else "sdpa"
  if fa3_active and best != "flash_fa3":
    restore = getattr(torch.nn.attention, "restore_flash_attention_impl", None)
    if restore is not None:
      restore()
  BACKEND = "flash" if best.startswith("flash") else best
  del q, k, v, reference
  torch.cuda.empty_cache()
  return {"attention_backend": best, "attention_ms_at_2k": timings}


# ----------------------------------------------------------------------------------------
# Compilation and timing
# ----------------------------------------------------------------------------------------

def compile_blocks(transformer: torch.nn.Module) -> dict[str, Any]:
  import torch._dynamo

  torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
  for layer in transformer.layers:
    layer.compile(dynamic=True)
  return {"compiled": f"{len(transformer.layers)} transformer blocks (dynamic shapes)"}


def instrument(pipe: Any) -> None:
  """Record seconds spent in text encoding and VAE decoding on pipe._timings."""
  pipe._timings = {}
  for name in ("_encode_text", "_decode"):
    original = getattr(pipe, name)

    def wrapped(*args, _original=original, _name=name, **kwargs):  # noqa: ANN002, ANN003, ANN202
      if torch.cuda.is_available():
        torch.cuda.synchronize()
      started = time.time()
      result = _original(*args, **kwargs)
      if torch.cuda.is_available():
        torch.cuda.synchronize()
      pipe._timings[_name.strip("_")] = round(time.time() - started, 3)
      return result

    setattr(pipe, name, wrapped)


def optimize(pipe: Any, lora_path: str | None) -> dict[str, Any]:
  """Apply everything, in the order that matters (merge before compile)."""
  torch.backends.cudnn.benchmark = True  # VAE convs: pick fastest algorithm per shape
  transformer = pipe.conditional_transformer
  report: dict[str, Any] = {}
  if lora_path:
    report.update(merge_lora(transformer, lora_path))
  patch_attention(transformer)
  report.update(pick_attention_backend())
  report.update(compile_blocks(transformer))
  instrument(pipe)
  return report
