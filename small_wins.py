"""Two small lossless savings in Ideogram 4.6 Dev's transformer forward.

CACHE: the text-feature projection (RMSNorm + a 12288 -> 4608 Linear over the whole
  sequence), the reference-latent projection, the token-type embeddings and the RoPE
  tables do not depend on the timestep or the noisy image. The pipeline passes the same
  tensors on every step, so they are computed once per request and reused. Bit-exact:
  text, reference and image tokens occupy disjoint positions, so the sum of the three
  projections has exactly one non-zero term per position, and the remaining adds keep
  the stock order.

SKIP_LAST: only the image tokens' output is used (the pipeline takes out[:, cond_len:]).
  In the last block the text and reference tokens are still needed as keys and values,
  but their queries, attention output, MLP and final layer are thrown away. They are
  skipped. Equal up to floating-point rounding (matrix multiplies on fewer rows).
  Positions before cond_len in the output are zeros instead of unused numbers.

Falls back to the stock path when a batch has padding (then MASK_FREE is False).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

import turbo_opt

CACHE = False
SKIP_LAST = False
COMPILE_LAST = True
_STATE: dict[str, Any] = {}
_LAST = None  # compiled last-block function


def clear() -> None:
  _STATE.clear()


def _constants(self, llm_features, ref_latents, position_ids, indicator, dtype):
  from ideogram4 import modeling_ideogram4_6 as m

  hit = (
    _STATE.get("llm") is llm_features and _STATE.get("ref") is ref_latents
    and _STATE.get("pos") is position_ids and _STATE.get("ind") is indicator
    and _STATE.get("dtype") == dtype
  )
  if CACHE and hit:
    return _STATE["const"]
  ind = indicator.to(torch.long)
  llm_mask = (ind == m.LLM_TOKEN_INDICATOR).to(dtype).unsqueeze(-1)
  out_mask = (ind == m.OUTPUT_IMAGE_INDICATOR).to(dtype).unsqueeze(-1)
  ref_mask = (ind == m.INPUT_IMAGE_LATENT_INDICATOR).to(dtype).unsqueeze(-1)
  llm = llm_features.to(dtype) * llm_mask
  ref = ref_latents.to(dtype) * ref_mask
  ref = self.ref_latent_proj(ref) * ref_mask
  llm = self.llm_cond_proj(self.llm_cond_norm(llm)) * llm_mask
  img_emb = self.embed_image_indicator((ind == m.OUTPUT_IMAGE_INDICATOR).to(torch.long))
  ref_emb = self.reference_latent_indicator((ind == m.INPUT_IMAGE_LATENT_INDICATOR).to(torch.long))
  cos, sin = self.rotary_emb(position_ids)
  start = None
  if SKIP_LAST:  # first image token, if image tokens are one contiguous block at the end
    is_out = ind == m.OUTPUT_IMAGE_INDICATOR
    n_out = int(is_out[0].sum())
    first = ind.shape[1] - n_out
    if n_out > 0 and bool(is_out[:, first:].all()) and not bool(is_out[:, :first].any()):
      start = first
  const = {
    "out_mask": out_mask, "llm": llm, "ref": ref, "img_emb": img_emb, "ref_emb": ref_emb,
    "cos": cos.to(dtype), "sin": sin.to(dtype), "start": start,
  }
  if CACHE:
    _STATE.update(llm=llm_features, ref=ref_latents, pos=position_ids, ind=indicator,
                  dtype=dtype, const=const)
  return const


def _rope(x, cos, sin):
  from ideogram4 import modeling_ideogram4_6 as m

  return (x * cos.unsqueeze(1)) + (m._rotate_half(x) * sin.unsqueeze(1))


def _last_block(layer, h, cos, sin, adaln_input, start: int):
  """Last transformer block with queries and everything after attention computed only
  for the image tokens h[:, start:]. Returns the image tokens' hidden states."""
  attn = layer.attention
  mod = layer.adaln_modulation(adaln_input)
  scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
  gate_msa, gate_mlp = torch.tanh(gate_msa), torch.tanh(gate_mlp)
  scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
  b, length, _ = h.shape
  n = length - start
  hidden, heads, hd = attn.hidden_size, attn.num_heads, attn.head_dim
  xin = layer.attention_norm1(h) * scale_msa
  w = attn.qkv.weight
  q = F.linear(xin[:, start:], w[:hidden]).view(b, n, heads, hd)
  kv = F.linear(xin, w[hidden:]).view(b, length, 2, heads, hd)
  k, v = kv.unbind(dim=2)
  q = attn.norm_q(q).transpose(1, 2)
  k = attn.norm_k(k).transpose(1, 2)
  v = v.transpose(1, 2)
  q = _rope(q, cos[:, start:], sin[:, start:])
  k = _rope(k, cos, sin)
  out = turbo_opt._attend(q, k, v)
  out = attn.o(out.transpose(1, 2).reshape(b, n, hidden))
  x = h[:, start:]
  x = x + gate_msa * layer.attention_norm2(out)
  x = x + gate_mlp * layer.ffn_norm2(layer.feed_forward(layer.ffn_norm1(x) * scale_mlp))
  return x


def fast_forward(self, *, llm_features, x, ref_latents, t, position_ids, segment_ids, indicator):
  """Drop-in replacement for Ideogram4_6Transformer.forward (same inputs and output shape)."""
  global _LAST
  dtype = getattr(self.input_proj, "compute_dtype", None) or self.input_proj.weight.dtype
  c = _constants(self, llm_features, ref_latents, position_ids, indicator, dtype)
  out_mask = c["out_mask"]
  x = x.to(dtype) * out_mask
  x = self.input_proj(x) * out_mask
  t = t.to(dtype)
  t_cond = self.t_embedding(t)
  if t.dim() == 1:
    t_cond = t_cond.unsqueeze(1)
  adaln_input = F.silu(self.adaln_proj(t_cond))
  h = x + c["llm"] + c["ref"]
  h = h + c["img_emb"]
  h = h + c["ref_emb"]
  cos, sin = c["cos"], c["sin"]
  start = c["start"]
  skip = SKIP_LAST and turbo_opt.MASK_FREE and start is not None
  layers = self.layers[:-1] if skip else self.layers
  for layer in layers:
    h = layer(h, segment_ids=segment_ids, cos=cos, sin=sin, adaln_input=adaln_input)
  if not skip:
    return self.final_layer(h, c=adaln_input).to(torch.float32)
  if _LAST is None:
    _LAST = torch.compile(_last_block, dynamic=True) if COMPILE_LAST else _last_block
  try:
    img = _LAST(self.layers[-1], h, cos, sin, adaln_input, start)
  except Exception:  # noqa: BLE001  (compile problem: run the same code eagerly)
    _LAST = _last_block
    img = _LAST(self.layers[-1], h, cos, sin, adaln_input, start)
  img_out = self.final_layer(img, c=adaln_input).to(torch.float32)
  out = img_out.new_zeros(h.shape[0], h.shape[1], img_out.shape[-1])
  out[:, start:] = img_out
  return out


def install(pipe) -> None:
  """Call BEFORE turbo_opt.patch_attention (its mask-free wrapper then wraps this forward).
  With CACHE and SKIP_LAST both False the math is the stock forward's. The cache is
  cleared at the end of each request."""
  from ideogram4 import modeling_ideogram4_6 as m

  m.Ideogram4_6Transformer.forward = fast_forward
  decode = pipe._decode

  def decode_and_clear(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
    try:
      return decode(*args, **kwargs)
    finally:
      clear()

  pipe._decode = decode_and_clear
