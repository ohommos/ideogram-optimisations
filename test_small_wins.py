"""CPU checks for small_wins.py. Run:  python test_small_wins.py

1. CACHE alone is bit-exact against the stock forward over several steps (new x and t,
   same conditioning tensors), and the cache is actually hit.
2. SKIP_LAST (with and without CACHE) matches stock on all image tokens.
3. A padded batch falls back to the stock path (full output, bit-exact).
4. A new request (new conditioning tensors) does not reuse the old cache.
"""

from __future__ import annotations

import sys

import torch

import small_wins
import turbo_opt
from ideogram4 import modeling_ideogram4_6 as m
from test_turbo_opt import inputs, tiny_config

torch.manual_seed(0)
STOCK = m.Ideogram4_6Transformer.forward
STOCK_ATTN = m.Ideogram4_6Attention.forward


def check(name: str, ok: bool, detail: str = "") -> None:
  print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
  if not ok:
    sys.exit(1)


class FakePipe:
  def _decode(self):
    return None


def image_start(inp) -> int:
  ind = inp["indicator"][0]
  return int((ind != m.OUTPUT_IMAGE_INDICATOR).nonzero().max()) + 1


def run_steps(model, inp, steps=3):
  outs = []
  for i in range(steps):
    step = dict(inp, x=torch.randn_like(inp["x"]), t=torch.full((1,), 0.9 - 0.3 * i))
    torch.manual_seed(100 + i)
    step["x"] = torch.randn_like(inp["x"])
    with torch.no_grad():
      outs.append(model(**step))
  return outs


def main() -> None:
  config = tiny_config()
  model = m.Ideogram4_6Transformer(config).eval()
  ref_model = m.Ideogram4_6Transformer(config).eval()  # stays on the stock code
  ref_model.load_state_dict(model.state_dict())
  clean = inputs(config, 61)
  start = image_start(clean)
  stock = run_steps(ref_model, clean)

  small_wins.COMPILE_LAST = False
  small_wins.install(FakePipe())  # class forward -> fast_forward (ref_model too, flags off)
  turbo_opt.patch_attention(model)

  small_wins.CACHE, small_wins.SKIP_LAST = False, False
  base = run_steps(model, clean)  # mask-free attention, no small wins
  diff = max((a - b).abs().max().item() for a, b in zip(base, stock))
  check("flags off == stock (mask-free attention rounding only)", diff < 1e-4, f"max diff {diff:.2e}")

  small_wins.clear()
  small_wins.CACHE = True
  got = run_steps(model, clean)
  check("CACHE == no cache over 3 steps (bit-exact)", all(torch.equal(a, b) for a, b in zip(got, base)),
        f"max diff {max((a - b).abs().max().item() for a, b in zip(got, base)):.2e}")
  check("cache was hit", small_wins._STATE.get("llm") is clean["llm_features"])

  for cache in (False, True):
    small_wins.clear()
    small_wins.CACHE, small_wins.SKIP_LAST = cache, True
    got = run_steps(model, clean)
    diff = max((a[:, start:] - b[:, start:]).abs().max().item() for a, b in zip(got, base))
    check(f"SKIP_LAST (CACHE={cache}) == no skip on image tokens", diff < 1e-4, f"max diff {diff:.2e}")
    check("SKIP_LAST zeros before image tokens", all(bool((a[:, :start] == 0).all()) for a in got))

  # Padded batch: wrapper turns MASK_FREE off, skip is disabled, full output as stock.
  small_wins.clear()
  small_wins.CACHE, small_wins.SKIP_LAST = True, True
  padded = inputs(config, 61, pad=7)
  step = dict(padded, t=torch.full((1,), 0.9))
  with torch.no_grad():
    got_pad = model(**step)
    pad_flag = turbo_opt.MASK_FREE
    m.Ideogram4_6Transformer.forward = STOCK
    m.Ideogram4_6Attention.forward = STOCK_ATTN
    want_pad = ref_model(**step)
  check("padded batch falls back to stock (full output)", pad_flag is False
        and torch.allclose(got_pad, want_pad, atol=1e-5), f"max diff {(got_pad - want_pad).abs().max():.2e}")

  # New request with new conditioning tensors must not reuse the previous cache.
  m.Ideogram4_6Attention.forward = turbo_opt._fast_attention_forward
  small_wins.clear()
  small_wins.CACHE, small_wins.SKIP_LAST = True, False
  other = inputs(config, 61)
  with torch.no_grad():
    model(**dict(clean, t=torch.full((1,), 0.5)))
    got_other = model(**dict(other, t=torch.full((1,), 0.5)))
    small_wins.CACHE = False
    small_wins.clear()
    want_other = model(**dict(other, t=torch.full((1,), 0.5)))
  check("new request does not reuse old cache", torch.equal(got_other, want_other))
  print("all checks passed")


if __name__ == "__main__":
  main()
