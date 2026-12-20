"""Stage 10: four small lossless options, each switchable for A/B timing.

ROWS (idea 4): the text-feature projection (RMSNorm over 53,248 features + a 53,248 -> 4,608
  Linear) runs on the text rows only instead of every row of the packed sequence (~15k at 2K,
  all zeros except the text). Same math on the rows that matter; other rows are exactly zero
  either way. Replaces small_wins._constants (caching behaviour unchanged).

FUSE (idea 6a): the MLP's two input projections (w1, w3: 4,608 -> 12,288 each) run as one
  4,608 -> 24,576 matmul, then split. Same dot products, one larger kernel.

autotune_blocks (idea 6b): recompile the blocks with Inductor's max-autotune (no CUDA graphs),
  which benchmarks matmul kernels (cuBLAS, Triton, CUTLASS) and can fuse the elementwise work
  around them. Slower compile; the snapshot absorbs that in deployment.

compile_vae (idea 5): the VAE decoder in channels-last memory layout, torch.compile'd.

png_seconds (idea 3): PNG encode time at the default level vs compress_level=1 (same pixels).

All are equal up to floating-point rounding (different kernel shapes); none changes the model.
"""

from __future__ import annotations

import copy
import io
import time
from typing import Any

import torch
import torch.nn.functional as F

import small_wins

ROWS = False
FUSE = False
VAE = False

_stock_constants = small_wins._constants


def _constants(self, llm_features, ref_latents, position_ids, indicator, dtype):  # noqa: ANN001, ANN202
  """small_wins._constants with the text projection computed on the text rows only."""
  if not ROWS:
    return _stock_constants(self, llm_features, ref_latents, position_ids, indicator, dtype)
  from ideogram4 import modeling_ideogram4_6 as m

  state = small_wins._STATE
  hit = (
    state.get("llm") is llm_features and state.get("ref") is ref_latents
    and state.get("pos") is position_ids and state.get("ind") is indicator
    and state.get("dtype") == dtype and state.get("rows") is True
  )
  if small_wins.CACHE and hit:
    return state["const"]
  ind = indicator.to(torch.long)
  is_llm = ind == m.LLM_TOKEN_INDICATOR
  out_mask = (ind == m.OUTPUT_IMAGE_INDICATOR).to(dtype).unsqueeze(-1)
  ref_mask = (ind == m.INPUT_IMAGE_LATENT_INDICATOR).to(dtype).unsqueeze(-1)
  ref = ref_latents.to(dtype) * ref_mask
  ref = self.ref_latent_proj(ref) * ref_mask
  llm = torch.zeros(*ind.shape, self.llm_cond_proj.out_features, device=ind.device, dtype=dtype)
  if bool(is_llm.any()):
    rows = llm_features[is_llm].to(dtype)  # (n_text, 53248): the only non-zero rows
    llm[is_llm] = self.llm_cond_proj(self.llm_cond_norm(rows))
  img_emb = self.embed_image_indicator((ind == m.OUTPUT_IMAGE_INDICATOR).to(torch.long))
  ref_emb = self.reference_latent_indicator((ind == m.INPUT_IMAGE_LATENT_INDICATOR).to(torch.long))
  cos, sin = self.rotary_emb(position_ids)
  start = None
  if small_wins.SKIP_LAST:  # same rule as small_wins: image tokens one block at the end
    is_out = ind == m.OUTPUT_IMAGE_INDICATOR
    n_out = int(is_out[0].sum())
    first = ind.shape[1] - n_out
    if n_out > 0 and bool(is_out[:, first:].all()) and not bool(is_out[:, :first].any()):
      start = first
  const = {
    "out_mask": out_mask, "llm": llm, "ref": ref, "img_emb": img_emb, "ref_emb": ref_emb,
    "cos": cos.to(dtype), "sin": sin.to(dtype), "start": start,
  }
  if small_wins.CACHE:
    state.update(llm=llm_features, ref=ref_latents, pos=position_ids, ind=indicator,
                 dtype=dtype, const=const, rows=True)
  return const


# ----------------------------------------------------------------------------------------
# Fused MLP input projection
# ----------------------------------------------------------------------------------------

def _mlp_forward(self, x):  # noqa: ANN001, ANN202
  if FUSE and getattr(self, "w13", None) is not None:
    a, b = F.linear(x, self.w13).chunk(2, dim=-1)
    return self.w2(F.silu(a) * b)
  return self.w2(F.silu(self.w1(x)) * self.w3(x))


@torch.no_grad()
def build_fused(transformer: torch.nn.Module) -> dict[str, Any]:
  """(Re)build w13 = [w1; w3] for every block. Call again after merging a LoRA.
  Keeps w1/w3 for the unfused path (A/B testing): ~7.7 GB extra GPU memory while testing."""
  from ideogram4 import modeling_ideogram4_6 as m

  m.Ideogram4_6MLP.forward = _mlp_forward
  for layer in transformer.layers:
    ff = layer.feed_forward
    ff.w13 = torch.cat([ff.w1.weight, ff.w3.weight], dim=0).contiguous()
  return {"fused_mlp_blocks": len(transformer.layers)}


def autotune_blocks(transformer: torch.nn.Module) -> dict[str, Any]:
  import torch._dynamo
  import torch._inductor.config as inductor_config

  torch._dynamo.reset()
  inductor_config.max_autotune_gemm_backends = "ATEN,TRITON,CUTLASS"
  for layer in transformer.layers:
    layer._compiled_call_impl = None
    layer.compile(dynamic=True, mode="max-autotune-no-cudagraphs")
  return {"compiled": "max-autotune-no-cudagraphs"}


# ----------------------------------------------------------------------------------------
# VAE decoder
# ----------------------------------------------------------------------------------------

def install_vae(pipe) -> None:  # noqa: ANN001
  """pipe.autoencoder.decoder -> switch between the stock decoder and a channels-last,
  compiled copy (toggle with VAE)."""
  stock = pipe.autoencoder.decoder
  fast = copy.deepcopy(stock).to(memory_format=torch.channels_last)
  compiled = torch.compile(fast, dynamic=False)

  class Switch(torch.nn.Module):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
      if VAE:
        return compiled(z.contiguous(memory_format=torch.channels_last)).contiguous()
      return stock(z)

  pipe.autoencoder.decoder = Switch()


def png_seconds(image) -> dict[str, float]:  # noqa: ANN001
  out = {}
  for level in (6, 1):
    started = time.time()
    image.save(io.BytesIO(), format="PNG", compress_level=level)
    out[f"png_level_{level}"] = round(time.time() - started, 3)
  started = time.time()
  image.save(io.BytesIO(), format="JPEG", quality=92)
  out["jpeg_92"] = round(time.time() - started, 3)
  return out


def install(pipe) -> None:  # noqa: ANN001
  """After small_wins.install. Everything starts switched off."""
  small_wins._constants = _constants
  build_fused(pipe.conditional_transformer)
  install_vae(pipe)
