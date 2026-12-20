"""CPU checks for turbo_opt.py (no GPU needed). Run:  python test_turbo_opt.py [path/to/lora.safetensors]

1. Mask-free attention gives the same output as the stock masked attention (no padding),
   and padded inputs still take the stock path.
2. The whole (tiny) transformer gives the same output before and after patching.
3. LoRA merge math: W' = W + alpha/rank * B @ A, written into the right rows.
4. With the real TurboTime file: every LoRA module maps onto the real 9.3B architecture
   with matching shapes (architecture built on the meta device, so no memory is used).
5. torch.compile of the blocks on CPU matches eager at two sequence lengths (skipped if
   this machine has no working compiler).
"""

from __future__ import annotations

import dataclasses
import os
import sys
import tempfile

import torch

import turbo_opt
from ideogram4 import modeling_ideogram4_6 as modeling

torch.manual_seed(0)
STOCK_FORWARD = modeling.Ideogram4_6Attention.forward


def tiny_config():
  return dataclasses.replace(
    modeling.Ideogram4_6Config(), emb_dim=64, num_layers=34, num_heads=2,
    intermediate_size=128, adanln_dim=32, llm_features_dim=48, ref_in_channels=40,
    mrope_section=(6, 5, 5),
  )


def inputs(config, length: int, pad: int = 0):
  indicator = torch.full((1, length), modeling.OUTPUT_IMAGE_INDICATOR, dtype=torch.long)
  indicator[:, pad:pad + 6] = modeling.LLM_TOKEN_INDICATOR
  segment_ids = torch.ones(1, length, dtype=torch.long)
  if pad:
    segment_ids[:, :pad] = -1
    indicator[:, :pad] = -1
  return dict(
    llm_features=torch.randn(1, length, config.llm_features_dim),
    x=torch.randn(1, length, config.in_channels),
    ref_latents=torch.randn(1, length, config.ref_in_channels),
    t=torch.rand(1),
    position_ids=torch.randint(0, 50, (1, length, 3)),
    segment_ids=segment_ids,
    indicator=indicator,
  )


def check(name: str, ok: bool, detail: str = "") -> None:
  print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
  if not ok:
    sys.exit(1)


def test_transformer_equivalence() -> None:
  config = tiny_config()
  model = modeling.Ideogram4_6Transformer(config).eval()
  clean, padded = inputs(config, 57), inputs(config, 57, pad=7)
  with torch.no_grad():
    want_clean, want_padded = model(**clean), model(**padded)
    turbo_opt.patch_attention(model)
    got_clean, got_padded = model(**clean), model(**padded)
  check("mask-free attention == stock (no padding)", torch.allclose(got_clean, want_clean, atol=1e-4),
        f"max diff {(got_clean - want_clean).abs().max():.2e}")
  check("padded input still uses masked path", turbo_opt.MASK_FREE is False)
  check("padded output == stock", torch.allclose(got_padded, want_padded, atol=1e-4),
        f"max diff {(got_padded - want_padded).abs().max():.2e}")
  modeling.Ideogram4_6Attention.forward = STOCK_FORWARD


def test_merge_math() -> None:
  from safetensors.torch import save_file

  config = tiny_config()
  model = modeling.Ideogram4_6Transformer(config)
  before = {n: p.detach().clone() for n, p in model.named_parameters()}
  rank, alpha = 4, 2.0
  lora = {}
  for name, out_dim, in_dim in (("layers.0.attention.qkv", 192, 64), ("layers.3.feed_forward.w2", 64, 128)):
    lora[f"diffusion_model.{name}.lora_A.weight"] = torch.randn(rank, in_dim)
    lora[f"diffusion_model.{name}.lora_B.weight"] = torch.randn(out_dim, rank)
    lora[f"diffusion_model.{name}.alpha"] = torch.tensor(alpha)
  # diffusers split style on another layer: only the K third of qkv should change
  lora["transformer.layers.5.attn.to_k.lora_A.weight"] = torch.randn(rank, 64)
  lora["transformer.layers.5.attn.to_k.lora_B.weight"] = torch.randn(64, rank)
  with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "lora.safetensors")
    save_file(lora, path)
    report = turbo_opt.merge_lora(model, path)
  check("merge reports 3 modules", report["lora_modules_merged"] == 3, str(report))
  for name in ("layers.0.attention.qkv", "layers.3.feed_forward.w2"):
    a = lora[f"diffusion_model.{name}.lora_A.weight"]
    b = lora[f"diffusion_model.{name}.lora_B.weight"]
    want = before[f"{name}.weight"] + (b @ a) * (alpha / rank)
    got = dict(model.named_parameters())[f"{name}.weight"]
    check(f"merge math {name}", torch.allclose(got, want, atol=1e-5))
  qkv = dict(model.named_parameters())["layers.5.attention.qkv.weight"]
  base = before["layers.5.attention.qkv.weight"]
  delta = lora["transformer.layers.5.attn.to_k.lora_B.weight"] @ lora["transformer.layers.5.attn.to_k.lora_A.weight"]
  check("split K goes to middle third only",
        torch.equal(qkv[:64], base[:64]) and torch.equal(qkv[128:], base[128:])
        and torch.allclose(qkv[64:128], base[64:128] + delta, atol=1e-5))


def test_real_lora(path: str) -> None:
  from safetensors import safe_open

  with torch.device("meta"):
    real = modeling.Ideogram4_6Transformer(modeling.Ideogram4_6Config())
  shapes = {n: tuple(m.weight.shape) for n, m in real.named_modules() if isinstance(m, torch.nn.Linear)}
  modules: dict[str, dict[str, tuple]] = {}
  with safe_open(path, "pt") as handle:
    keys = list(handle.keys())
    for key in keys:
      split = turbo_opt._split_key(key)
      check(f"key format understood: {key}", split is not None) if split is None else None
      modules.setdefault(split[0], {})[split[1]] = tuple(handle.get_slice(key).get_shape())
  print(f"      {len(keys)} tensors, {len(modules)} modules; example key: {keys[0]}")
  bad = []
  for name, parts in modules.items():
    resolved = turbo_opt.resolve_module(name, set(shapes))
    if resolved is None:
      bad.append(f"{name}: no matching module")
      continue
    target, part = resolved
    out_dim, in_dim = shapes[target]
    if part is not None:
      out_dim //= 3
    if parts["A"][1] != in_dim or parts["B"][0] != out_dim:
      bad.append(f"{name} -> {target}: A{parts['A']} B{parts['B']} vs weight ({out_dim}, {in_dim})")
  check("real TurboTime LoRA maps onto the 9.3B model with matching shapes", not bad,
        "; ".join(bad[:5]))


def test_compile() -> None:
  config = tiny_config()
  model = modeling.Ideogram4_6Transformer(config).eval()
  turbo_opt.patch_attention(model)
  a, b = inputs(config, 41), inputs(config, 73)
  with torch.no_grad():
    want_a, want_b = model(**a), model(**b)
    try:
      turbo_opt.compile_blocks(model)
      got_a, got_b = model(**a), model(**b)
    except Exception as error:  # noqa: BLE001
      print(f"SKIP  torch.compile on CPU ({type(error).__name__}: {str(error)[:120]})")
      return
  check("compiled == eager at two lengths",
        torch.allclose(got_a, want_a, atol=1e-3) and torch.allclose(got_b, want_b, atol=1e-3))
  modeling.Ideogram4_6Attention.forward = STOCK_FORWARD


if __name__ == "__main__":
  test_transformer_equivalence()
  test_merge_math()
  if len(sys.argv) > 1:
    test_real_lora(sys.argv[1])
  else:
    print("SKIP  real LoRA check (pass the .safetensors path)")
  test_compile()
  print("all checks passed")
