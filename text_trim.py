"""Run the Qwen3-VL text encoder on the text tokens only (lossless).

Stock Ideogram 4.6 calls the 8B text encoder on the WHOLE packed sequence: token_ids has
one slot per text token, reference-latent token and output-image token, so a 2K edit
(2048x1536 output + 2048x1536 reference) runs Qwen3-VL over ~15,400 positions to get
features for ~50-300 text tokens. The extra positions hold token id 0, are masked out of
attention as keys, and their hidden states are zeroed afterwards.

The encoder is causal and the layout is [left pad][text][reference][image], so no text
token can see anything after the last text column. Cutting the sequence right after the
last text column therefore gives the same text features (up to bf16 rounding from
different matrix shapes) at a fraction of the cost: ~250 TFLOP of matmuls plus ~140 TFLOP
of masked attention per request at 2K, which is roughly one to two denoising steps.

Returns the same (B, L, 53248) float32 tensor as before, zero beyond the text, so nothing
downstream changes. Install once after the pipeline loads: text_trim.install(pipe).
(Install after turbo_opt.instrument so its text-encoder timing measures the trimmed call.)
"""

from __future__ import annotations

ENABLED = True  # flip to False to get the stock behaviour back (for A/B timing)


def install(pipe) -> None:  # noqa: ANN001
  from ideogram4.constants import LLM_TOKEN_INDICATOR

  original = pipe._encode_text

  def encode_text(token_ids, text_position_ids, indicator, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
    batch, length = token_ids.shape
    if not ENABLED:
      return original(token_ids, text_position_ids, indicator, *args, **kwargs)
    is_text = (indicator == LLM_TOKEN_INDICATOR).any(dim=0)
    if not bool(is_text.any()):
      return original(token_ids, text_position_ids, indicator, *args, **kwargs)
    end = int(is_text.nonzero().max()) + 1  # one past the last text column in the batch
    if end == length:
      return original(token_ids, text_position_ids, indicator, *args, **kwargs)
    feats = original(token_ids[:, :end], text_position_ids[:, :end], indicator[:, :end],
                     *args, **kwargs)
    out = feats.new_zeros(batch, length, feats.shape[-1])
    out[:, :end] = feats
    return out

  pipe._encode_text = encode_text
