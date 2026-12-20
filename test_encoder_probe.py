"""CPU check for encoder_probe.py with a tiny random Qwen3-VL: the layer-by-layer streaming
path gives the same taps as Ideogram's own _get_qwen3_vl_embeddings, and project() matches
the transformer's llm_cond_norm + llm_cond_proj."""
import os, sys, tempfile, types
import torch
from safetensors.torch import save_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import encoder_probe as ep
from transformers import AutoModel, Qwen3VLConfig
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline
from ideogram4.modeling_ideogram4_6 import Ideogram4_6RMSNorm

torch.manual_seed(0)
cfg = Qwen3VLConfig()
tc = cfg.text_config
tc.num_hidden_layers, tc.hidden_size, tc.intermediate_size = 36, 64, 128
tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim = 4, 2, 16
tc.vocab_size = 1000
tc.rope_scaling = {"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True}
tc.rope_parameters = {"rope_type": "default", "rope_theta": 5e6, "mrope_section": [2, 3, 3], "mrope_interleaved": True}
cfg.vision_config.depth = 1; cfg.vision_config.hidden_size = 32; cfg.vision_config.out_hidden_size = 64
cfg.vision_config.intermediate_size = 64; cfg.vision_config.num_heads = 2
cfg.vision_config.deepstack_visual_indexes = []
model = AutoModel.from_config(cfg).eval().to(torch.float32)
tc = model.config.text_config
tc._attn_implementation = "sdpa"

pipe = types.SimpleNamespace(text_encoder=model)
pipe._get_qwen3_vl_embeddings = types.MethodType(Ideogram4_6Pipeline._get_qwen3_vl_embeddings, pipe)

with tempfile.TemporaryDirectory() as d:
  path = os.path.join(d, "model.safetensors")
  save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path)
  ckpt = ep.Checkpoint([ep.Safetensors(path)])
  sizes = {"visual": sum(ckpt.nbytes(k) for k in ckpt.keys() if "visual" in k)}
  assert sizes["visual"] > 0
  emb = ckpt.get(ep.find_key(ckpt, "embed_tokens.weight"))
  worst = 0.0
  for n in (1, 7, 40):
    ids = torch.randint(1, 1000, (n,))
    with torch.no_grad():
      stock = pipe._get_qwen3_vl_embeddings(ids[None], torch.ones(1, n, dtype=torch.long),
                                            torch.arange(n)[None])
    h = emb[ids].float()[None]
    (pe, pos) = ep.rotary(tc, n, torch.float32)
    mine = []
    for i in range(tc.num_hidden_layers):
      state = {name: ckpt.get(key).float() for name, key in ep.layer_keys(ckpt, i).items()}
      layer = ep.build_layer(tc, i, state, torch.float32)
      with torch.no_grad():
        h = ep.run_layer(layer, h, pe, pos, ep.causal(n, torch.float32))
      if i in ep.TAPS:
        mine.append(h[0])
    assert len(mine) == len(stock) == 13
    for a, b in zip(stock, mine):
      worst = max(worst, (a[0] - b).abs().max().item())

    # projection vs the transformer modules
    D = 64 * 13
    norm = Ideogram4_6RMSNorm(D); norm.weight.data = torch.rand(D) + 0.5
    proj = torch.nn.Linear(D, 24)
    with torch.no_grad():
      stacked = torch.stack(stock, 0).permute(1, 2, 3, 0).reshape(1, n, -1)
      want = proj(norm(stacked))[0]
    got = ep.project(mine, norm.weight.data, proj.weight.data, proj.bias.data)
    assert (want - got).abs().max() < 1e-4, (want - got).abs().max()
    sh = ep.tap_shares(mine, norm.weight.data, proj.weight.data)
    assert abs(sum(sh) - 1) < 1e-6 and len(sh) == 13

  print(f"streamed taps vs Ideogram: max abs diff {worst:.2e}")
  assert worst < 1e-4

# quantizers sanity
w = torch.randn(64, 256)
for name, q in ep.WEIGHT_VARIANTS.items():
  e = ((q(w) - w).norm() / w.norm()).item()
  print(f"{name}: rel weight error {e:.4f}")
  assert e < {"fp8": 0.05, "int8": 0.01, "int4": 0.15}[name]
print("OK")
