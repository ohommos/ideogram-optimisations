"""Run Ideogram 4.6's text encoder (Qwen3-VL) in a separate container.

The image container keeps the tokenizer (to lay out the packed sequence) but not the
encoder. The encoder container returns, for one prompt, exactly the tensor stock
_encode_text would put at the text positions: the 13 tapped hidden states stacked in
Ideogram's order (hidden index major, tap index minor), shape (n_text, 53248), in the
encoder's dtype (bf16). The image container scatters it into the (B, L, 53248) float32
tensor the transformer expects. Same math as stock; on different GPUs only kernel rounding
can differ.

Only the language model runs: the vision tower is never used by Ideogram and is dropped.
"""

from __future__ import annotations

from typing import Any

import torch

# Features for the next _encode_text call (image side): a tensor, or a callable returning one
# (called only when the pipeline reaches text encoding, so reference-image preparation on the
# image GPU overlaps with waiting for the encoder).
PENDING: Any = None
LAST: dict[str, Any] = {}


# ----------------------------------------------------------------------------- encoder side
def chat_text(prompt: str, has_images: bool) -> str:
  """Same wrapper as Ideogram4_6Pipeline._tokenize (generation prompt only without images)."""
  text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
  if not has_images:
    text += "<|im_start|>assistant\n"
  return text


def drop_vision(model: Any) -> int:
  """Remove the vision tower from a loaded Qwen3VLModel. Returns parameters freed."""
  visual = getattr(model, "visual", None)
  if visual is None:
    return 0
  n = sum(p.numel() for p in visual.parameters())
  model.visual = None
  return n


@torch.no_grad()
def encode(text_encoder: Any, tokenizer: Any, prompt: str, has_images: bool) -> torch.Tensor:
  """(n_text, hidden * taps) features, stock order and dtype, for one prompt."""
  import types

  from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

  device = text_encoder.language_model.embed_tokens.weight.device
  ids = tokenizer(chat_text(prompt, has_images), return_tensors="pt",
                  add_special_tokens=False)["input_ids"].to(device)
  n = ids.shape[1]
  shim = types.SimpleNamespace(text_encoder=text_encoder)
  taps = Ideogram4_6Pipeline._get_qwen3_vl_embeddings(
    shim, ids, torch.ones(1, n, dtype=torch.long, device=device),
    torch.arange(n, device=device)[None])
  stacked = torch.stack(taps, dim=0).permute(1, 2, 3, 0).reshape(n, -1)
  return stacked


def to_bytes(t: torch.Tensor) -> dict[str, Any]:
  t = t.contiguous().cpu()
  if t.dtype == torch.bfloat16:
    raw = t.view(torch.int16).numpy().tobytes()
  else:
    raw = t.numpy().tobytes()
  return {"data": raw, "shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch.")}


def from_bytes(d: dict[str, Any]) -> torch.Tensor:
  dtype = getattr(torch, d["dtype"])
  buf = bytearray(d["data"])
  if dtype == torch.bfloat16:
    return torch.frombuffer(buf, dtype=torch.int16).view(torch.bfloat16).reshape(d["shape"])
  return torch.frombuffer(buf, dtype=dtype).reshape(d["shape"])


# ------------------------------------------------------------------------------- image side
def install(pipe: Any) -> None:
  """Replace pipe._encode_text with one that uses PENDING (set per request).

  With PENDING unset (warm-up before the snapshot) it returns zeros of the right shape, so
  every kernel can still be compiled without an encoder on this GPU.
  """
  from ideogram4.constants import LLM_TOKEN_INDICATOR, QWEN3_VL_ACTIVATION_LAYERS

  width = 4096 * len(QWEN3_VL_ACTIVATION_LAYERS)

  def encode_text(token_ids, text_position_ids, indicator):  # noqa: ANN001, ANN202
    global PENDING
    batch, length = token_ids.shape
    feats, PENDING = PENDING, None
    LAST.clear()
    if callable(feats):
      import time
      started = time.time()
      feats = feats()
      LAST["wait_seconds"] = round(time.time() - started, 3)
    dim = width if feats is None else feats.shape[-1]
    out = torch.zeros(batch, length, dim, dtype=torch.float32, device=token_ids.device)
    if feats is None:
      LAST["features"] = "zeros (warm-up)"
      return out
    is_text = indicator == LLM_TOKEN_INDICATOR
    for b in range(batch):
      cols = is_text[b].nonzero().squeeze(-1)
      if cols.numel() != feats.shape[0]:
        raise ValueError(f"encoder sent {feats.shape[0]} text tokens, layout has {cols.numel()}")
      out[b, cols] = feats.to(token_ids.device).to(torch.float32)
    LAST["features"] = "remote"
    return out

  pipe._encode_text = encode_text
