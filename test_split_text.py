"""CPU check: text features computed apart (split_text.encode) and scattered in by
split_text.install give exactly stock _encode_text, for text-to-image and edit layouts."""
import os, sys, types
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import split_text
from transformers import AutoModel, Qwen3VLConfig, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig

torch.manual_seed(0)
cfg = Qwen3VLConfig()
tc = cfg.text_config
tc.num_hidden_layers, tc.hidden_size, tc.intermediate_size = 36, 64, 128
tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim = 4, 2, 16
tc.vocab_size = 1000
tc.rope_parameters = {"rope_type": "default", "rope_theta": 5e6, "mrope_section": [2, 3, 3], "mrope_interleaved": True}
cfg.vision_config.depth = 1; cfg.vision_config.hidden_size = 32; cfg.vision_config.out_hidden_size = 64
cfg.vision_config.intermediate_size = 64; cfg.vision_config.num_heads = 2
cfg.vision_config.deepstack_visual_indexes = []
model = AutoModel.from_config(cfg).eval().to(torch.float32)

vocab = {f"w{i}": i for i in range(990)}
for i, s in enumerate(["<|im_start|>", "<|im_end|>", "user", "assistant", "[UNK]"]):
  vocab[s] = 990 + i
tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]")
tok.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})

# stock pipeline pieces, on a namespace (no transformer / VAE needed)
pipe = types.SimpleNamespace(text_encoder=model, text_tokenizer=tok, config=Ideogram4_6PipelineConfig())
for name in ("_get_qwen3_vl_embeddings", "_encode_text", "_tokenize"):
  setattr(pipe, name, types.MethodType(getattr(Ideogram4_6Pipeline, name), pipe))

from ideogram4.constants import LLM_TOKEN_INDICATOR, INPUT_IMAGE_LATENT_INDICATOR, OUTPUT_IMAGE_INDICATOR

def layout(prompt, has_images, n_ref=48, n_img=64):
  ids, n = pipe._tokenize(prompt, add_generation_prompt=not has_images)
  r = n_ref if has_images else 0
  L = n + r + n_img
  token_ids = torch.zeros(1, L, dtype=torch.long); token_ids[0, :n] = ids
  tpos = torch.zeros(1, L, 3, dtype=torch.long); p = torch.arange(n); tpos[0, :n] = torch.stack([p, p, p], 1)
  ind = torch.full((1, L), OUTPUT_IMAGE_INDICATOR); ind[0, :n] = LLM_TOKEN_INDICATOR
  ind[0, n:n + r] = INPUT_IMAGE_LATENT_INDICATOR
  return token_ids, tpos, ind

stock = pipe._encode_text
for prompt, has_images in (("w1 w2 w3 w4 w5", False), ("w9 w8 w7", True), ("w5 " * 40, True)):
  tid, tpos, ind = layout(prompt, has_images)
  want = stock(tid, tpos, ind)
  feats = split_text.encode(model, tok, prompt, has_images)
  feats = split_text.from_bytes(split_text.to_bytes(feats))      # wire round trip
  split = types.SimpleNamespace()
  split_text.install(split)
  split_text.PENDING = (lambda f=feats: f) if has_images else feats  # callable path too
  got = split._encode_text(tid, tpos, ind)
  assert got.shape == want.shape and got.dtype == want.dtype
  d = (got - want).abs().max().item()
  # stock runs the encoder over the whole packed sequence, so its fp32 reductions have other
  # shapes: rounding only. On the text slice alone (what text_trim does) it must be exact.
  n = feats.shape[0]
  exact = (got[:, :n] - stock(tid[:, :n], tpos[:, :n], ind[:, :n])).abs().max().item()
  print(f"{'edit' if has_images else 't2i '} n_text={n:3d} vs stock {d:.1e}, vs text-only stock {exact:.1e}")
  assert d < 1e-5 and exact == 0.0 and (got[:, n:] == 0).all(), (d, exact)
  assert split_text.PENDING is None and split_text.LAST["features"] == "remote"

# bf16 round trip is exact
x = torch.randn(5, 7).to(torch.bfloat16)
assert torch.equal(split_text.from_bytes(split_text.to_bytes(x)), x)
# warm-up path: zeros
split = types.SimpleNamespace(); split_text.install(split)
z = split._encode_text(*layout("w1", False))
assert (z == 0).all()
# vision drop
assert split_text.drop_vision(model) > 0 and model.visual is None
print("OK")
