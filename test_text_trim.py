"""CPU check: trimmed text encoding == stock text encoding, with a tiny random Qwen3-VL."""
import sys, types
import torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import text_trim
from transformers import AutoModel, Qwen3VLConfig
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline
from ideogram4.constants import LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR, INPUT_IMAGE_LATENT_INDICATOR, SEQUENCE_PADDING_INDICATOR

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

def make(texts, n_ref, n_img):
  refs = n_ref if isinstance(n_ref, list) else [n_ref] * len(texts)
  cond = max(t + r for t, r in zip(texts, refs))
  L = cond + n_img
  B = len(texts)
  tok = torch.zeros(B, L, dtype=torch.long); tpos = torch.zeros(B, L, 3, dtype=torch.long)
  ind = torch.full((B, L), SEQUENCE_PADDING_INDICATOR)
  for b, n in enumerate(texts):
    n_ref = refs[b]
    pad = cond - n - n_ref
    tok[b, pad:pad + n] = torch.randint(1, 1000, (n,))
    p = torch.arange(n); tpos[b, pad:pad + n] = torch.stack([p, p, p], 1)
    ind[b, pad:pad + n] = LLM_TOKEN_INDICATOR
    ind[b, pad + n:cond] = INPUT_IMAGE_LATENT_INDICATOR
    ind[b, cond:] = OUTPUT_IMAGE_INDICATOR
  return tok, tpos, ind

pipe = types.SimpleNamespace(text_encoder=model)
pipe._get_qwen3_vl_embeddings = types.MethodType(Ideogram4_6Pipeline._get_qwen3_vl_embeddings, pipe)
pipe._encode_text = types.MethodType(Ideogram4_6Pipeline._encode_text, pipe)
stock = pipe._encode_text
text_trim.install(pipe)
worst = 0.0
for texts, n_ref, n_img in [([37], 96, 384), ([5], 0, 256), ([20, 9], 48, 128), ([12, 30, 1], 0, 64),
                              ([40, 6], [0, 96], 128), ([3, 25, 14], [64, 0, 32], 96)]:
  tok, tpos, ind = make(texts, n_ref, n_img)
  a = stock(tok, tpos, ind); b = pipe._encode_text(tok, tpos, ind)
  assert a.shape == b.shape, (a.shape, b.shape)
  err = (a - b).abs().max().item() / max(a.abs().max().item(), 1e-9)
  worst = max(worst, err)
  print(f"texts={texts} ref={n_ref} img={n_img} L={tok.shape[1]} features={a.shape[-1]} rel_max_err={err:.2e}")
assert worst < 1e-5, worst
print("PASS: trimmed == stock (fp32, max relative error %.1e)" % worst)
