"""CPU check: stage10_opts ROWS and FUSE give the stock transformer output (fp32, tiny model)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import small_wins  # noqa: E402
import stage10_opts  # noqa: E402
import turbo_opt  # noqa: E402
from ideogram4 import modeling_ideogram4_6 as m  # noqa: E402
from ideogram4.constants import (  # noqa: E402
  INPUT_IMAGE_LATENT_INDICATOR, LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR,
)

torch.manual_seed(0)
cfg = m.Ideogram4_6Config(emb_dim=128, num_layers=3, num_heads=4, intermediate_size=96,
                          adanln_dim=16, llm_features_dim=40, mrope_section=(6, 5, 5))
model = m.Ideogram4_6Transformer(cfg).eval()
stock_forward = m.Ideogram4_6Transformer.forward
small_wins.COMPILE_LAST = False
small_wins.install(type("P", (), {"_decode": lambda *a, **k: None})())
stage10_opts.small_wins._constants = stage10_opts._constants
stage10_opts.build_fused(model)

n_text, n_ref, n_img = 7, 12, 30
L = n_text + n_ref + n_img
ind = torch.tensor([[LLM_TOKEN_INDICATOR] * n_text + [INPUT_IMAGE_LATENT_INDICATOR] * n_ref
                    + [OUTPUT_IMAGE_INDICATOR] * n_img])
llm = torch.randn(1, L, 40) * (ind == LLM_TOKEN_INDICATOR).unsqueeze(-1)
inputs = dict(llm_features=llm, x=torch.randn(1, L, 128), ref_latents=torch.randn(1, L, 512),
              t=torch.tensor([0.4]), position_ids=torch.randint(0, 50, (1, L, 3)),
              segment_ids=torch.ones(1, L, dtype=torch.long), indicator=ind)

with torch.no_grad():
  ref = stock_forward(model, **inputs)[:, -n_img:]
  worst = 0.0
  for cache in (False, True):
    for skip in (False, True):
      for rows in (False, True):
        for fuse in (False, True):
          small_wins.CACHE, small_wins.SKIP_LAST = cache, skip
          stage10_opts.ROWS, stage10_opts.FUSE = rows, fuse
          small_wins.clear()
          for _ in range(2):  # second call exercises the cache
            got = small_wins.fast_forward(model, **inputs)[:, -n_img:]
          err = ((got - ref).abs().max() / ref.abs().max()).item()
          worst = max(worst, err)
          print(f"cache={cache!s:5} skip={skip!s:5} rows={rows!s:5} fuse={fuse!s:5} rel_err={err:.1e}")
assert worst < 1e-5, worst
print(f"PASS (max relative error {worst:.1e})")
