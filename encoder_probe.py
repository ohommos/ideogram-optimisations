"""CPU-only probe of Ideogram 4.6's text encoder (Qwen3-VL 8B): what does the image model
actually use, and what can be trimmed?

No GPU needed. The Qwen3-VL language model is streamed one decoder layer at a time, so peak
RAM stays around 3-4 GB whatever the model size. Weights are read straight from the Hugging
Face repo with HTTP range requests (no 17 GB download to disk), or from a local folder.

What it measures, for a set of Sitra-style edit prompts:

1. Sizes: bytes of the vision tower, token embedding table and decoder layers in the
   text_encoder checkpoint (from the safetensors headers alone).
2. Per-tap share: Ideogram taps 13 hidden states (layers 0, 3, ..., 33, 35), concatenates
   them (53248 wide), RMS-normalises and projects them to 4608 with llm_cond_proj. That
   projection is the ONLY way text reaches the image model, so the 4608-wide projected
   features are what any trimmed encoder has to reproduce. We report how much of that
   output each tap contributes.
3. Error of trimmed variants against an fp32 reference, measured on the projected features:
     bf16      what the GPU runs today (the error floor we already accept)
     fp8       e4m3 weights, per-row scale (like Ideogram's own fp8 checkpoint)
     int8      symmetric per-row weights
     int4      symmetric weights, groups of 128
     cut-K     drop every decoder layer after K; taps after K reuse layer K's state
   All of these except bf16 are LOSSY. The numbers are a proxy: a small feature error is
   necessary but not proof of an identical image, which needs a GPU check.
4. CPU speed: seconds per decoder layer at a few prompt lengths (fp32, bf16, torch
   dynamic int8), scaled to all 36 layers.

Usage (CPU box, HF token that accepted the Ideogram licence in HF_TOKEN):
  python encoder_probe.py --out results/stage-12/probe.json
  python encoder_probe.py --quick          # 4 prompts, fewer variants, for a smoke test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from typing import Iterable

import torch
import torch.nn.functional as F

REPO = "ideogram-ai/Ideogram-4.6-dev"
TE_DIR = "text_encoder"
TR_INDEX = "transformer/diffusion_pytorch_model.safetensors.index.json"
TAPS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
          "F8_E4M3": torch.float8_e4m3fn, "I8": torch.int8, "U8": torch.uint8}

# Sitra's workload: edits of photos of people, plus a few template-style long prompts.
PROMPTS = [
  "Make her hair blonde",
  "Change the background to a beach at sunset",
  "Give him a short beard",
  "Turn this into a studio portrait with soft lighting",
  "Put a red wool scarf around her neck",
  "Make it look like a 1970s film photo with warm grain",
  "Replace the t-shirt with a navy blue suit and white shirt",
  "Add round gold glasses",
  "Change the season to winter with light snow falling",
  "Make the lighting dramatic, like a cinema still, keep the face exactly the same",
  "She is wearing a traditional embroidered dress, standing in an old stone courtyard",
  "Smiling, looking at the camera, natural daylight from a window on the left",
  "Professional LinkedIn headshot, grey backdrop, business casual clothes",
  "Turn the photo into a watercolor painting while keeping his likeness",
  "Add a cup of coffee in his hand and a cafe in the background",
  "Bold red lipstick and winged eyeliner, evening makeup look",
  "Wedding photo, white dress, garden with flowers, golden hour, shallow depth of field",
  "Make them look like an astronaut in a white space suit on the moon, earth in the sky",
  ("A cinematic fashion editorial portrait of the person in the reference photo, wearing a "
   "tailored camel coat over a black turtleneck, walking down a rain-soaked city street at "
   "night, neon reflections on wet pavement, 85mm lens, shallow depth of field, film grain, "
   "keep the face, skin tone and hairstyle identical to the reference"),
  ("Eid portrait of the person in the reference photo: elegant festive outfit in deep emerald "
   "with gold embroidery, warm lantern light, crescent moon decorations softly blurred in the "
   "background, joyful natural expression, high-end studio photography, 2K, sharp focus on the "
   "eyes, identity preserved exactly"),
  ("Vintage polaroid of the subject at a seaside fairground in the 1980s, candy-colored "
   "carousel lights behind, slightly faded colors, white polaroid border, handwritten caption "
   "at the bottom that says 'Summer 1986'"),
  ("Transform the photo into a magazine cover: bold serif title 'SITRA' at the top, the person "
   "centered in a confident pose, minimalist pastel backdrop, small cover lines on the left side"),
  "اجعل الخلفية صحراء عند الغروب",
  "ألبسه ثوبا أبيض وشماغا أحمر",
]


# ---------------------------------------------------------------------------- weight access
class Safetensors:
  """Lazy reader for one safetensors file, local path or remote URL (HTTP range reads)."""

  def __init__(self, src: str, token: str | None = None) -> None:
    self.src, self.token = src, token
    self.remote = src.startswith("http")
    if self.remote:
      import requests
      self.session = requests.Session()
    n = struct.unpack("<Q", self._read(0, 8))[0]
    self.header = json.loads(self._read(8, n))
    self.header.pop("__metadata__", None)
    self.base = 8 + n

  def _read(self, start: int, length: int) -> bytes:
    if not self.remote:
      with open(self.src, "rb") as f:
        f.seek(start)
        return f.read(length)
    headers = {"Range": f"bytes={start}-{start + length - 1}"}
    if self.token:
      headers["Authorization"] = f"Bearer {self.token}"
    for attempt in range(5):
      try:
        r = self.session.get(self.src, headers=headers, timeout=120)
        r.raise_for_status()
        if len(r.content) != length:
          raise OSError(f"short read {len(r.content)} != {length}")
        return r.content
      except Exception:  # noqa: BLE001
        if attempt == 4:
          raise
        time.sleep(2 ** attempt)
    raise AssertionError

  def keys(self) -> list[str]:
    return list(self.header)

  def nbytes(self, key: str) -> int:
    a, b = self.header[key]["data_offsets"]
    return b - a

  def get(self, key: str) -> torch.Tensor:
    meta = self.header[key]
    a, b = meta["data_offsets"]
    raw = bytearray(self._read(self.base + a, b - a))
    t = torch.frombuffer(raw, dtype=DTYPES[meta["dtype"]]) if raw else torch.empty(0)
    return t.reshape(meta["shape"])


class Checkpoint:
  """A (possibly sharded) checkpoint: key -> tensor, across shards."""

  def __init__(self, files: Iterable[Safetensors]) -> None:
    self.where: dict[str, Safetensors] = {}
    for f in files:
      for k in f.keys():
        self.where[k] = f

  def keys(self) -> list[str]:
    return list(self.where)

  def get(self, key: str) -> torch.Tensor:
    return self.where[key].get(key)

  def nbytes(self, key: str) -> int:
    return self.where[key].nbytes(key)


def open_checkpoint(repo: str, index_or_file: str, local: str | None, token: str | None) -> Checkpoint:
  """index_or_file is a path inside the repo: a .index.json or a single .safetensors."""
  def url(path: str) -> str:
    if local:
      return os.path.join(local, path)
    from huggingface_hub import hf_hub_url
    return hf_hub_url(repo, path)

  def fetch_json(path: str) -> dict:
    if local:
      with open(os.path.join(local, path)) as f:
        return json.load(f)
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(repo, path, token=token)) as f:
      return json.load(f)

  if index_or_file.endswith(".json"):
    index = fetch_json(index_or_file)
    folder = os.path.dirname(index_or_file)
    shards = sorted(set(index["weight_map"].values()))
    return Checkpoint(Safetensors(url(f"{folder}/{s}" if folder else s), token) for s in shards)
  return Checkpoint([Safetensors(url(index_or_file), token)])


def find_te_checkpoint(repo: str, local: str | None, token: str | None) -> Checkpoint:
  for name in (f"{TE_DIR}/model.safetensors.index.json", f"{TE_DIR}/model.safetensors"):
    try:
      return open_checkpoint(repo, name, local, token)
    except Exception:  # noqa: BLE001
      continue
  raise FileNotFoundError("no text_encoder checkpoint found")


def text_config(repo: str, local: str | None, token: str | None):  # noqa: ANN201
  from transformers import Qwen3VLConfig
  if local:
    path = os.path.join(local, TE_DIR, "config.json")
  else:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo, f"{TE_DIR}/config.json", token=token)
  with open(path) as f:
    data = json.load(f)
  cfg = Qwen3VLConfig(**{k: v for k, v in data.items() if k not in ("architectures",)})
  tc = cfg.text_config
  tc._attn_implementation = "sdpa"
  return tc


# ------------------------------------------------------------------------------- quantizers
def q_fp8(w: torch.Tensor) -> torch.Tensor:
  scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448.0
  return (w / scale).to(torch.float8_e4m3fn).to(torch.float32) * scale


def q_int(w: torch.Tensor, bits: int, group: int | None) -> torch.Tensor:
  qmax = 2 ** (bits - 1) - 1
  shape = w.shape
  g = w.reshape(-1, group) if group else w
  scale = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
  return ((g / scale).round().clamp(-qmax - 1, qmax) * scale).reshape(shape)


WEIGHT_VARIANTS = {
  "fp8": q_fp8,
  "int8": lambda w: q_int(w, 8, None),
  "int4": lambda w: q_int(w, 4, 128),
}


# ------------------------------------------------------------------------------- the model
def layer_keys(ckpt: Checkpoint, i: int) -> dict[str, str]:
  """Map a decoder layer's own parameter names to checkpoint keys."""
  marker = f"language_model.layers.{i}."
  out = {}
  for k in ckpt.keys():
    pos = k.find(marker)
    if pos >= 0 and (pos == 0 or k[pos - 1] == "."):
      out[k[pos + len(marker):]] = k
  if not out:
    raise KeyError(f"no weights for decoder layer {i}")
  return out


def find_key(ckpt: Checkpoint, suffix: str) -> str:
  hits = [k for k in ckpt.keys() if k.endswith(suffix) and "visual" not in k]
  if len(hits) != 1:
    raise KeyError(f"{suffix}: {hits}")
  return hits[0]


def build_layer(tc, i: int, state: dict[str, torch.Tensor], dtype: torch.dtype):  # noqa: ANN001, ANN201
  from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer
  with torch.device("meta"):
    layer = Qwen3VLTextDecoderLayer(tc, i)
  layer.load_state_dict({k: v.to(dtype) for k, v in state.items()}, assign=True)
  return layer.eval()


def rotary(tc, n: int, dtype: torch.dtype):  # noqa: ANN001, ANN201
  from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding
  rot = Qwen3VLTextRotaryEmbedding(tc)
  pos = torch.arange(n)[None, None, :].expand(3, 1, n)
  x = torch.zeros(1, n, tc.hidden_size, dtype=dtype)
  return rot(x, pos), pos[0]


def causal(n: int, dtype: torch.dtype) -> torch.Tensor:
  m = torch.full((n, n), float("-inf"), dtype=dtype).triu(1)
  return m[None, None]


def run_layer(layer, h, pe, pos, mask):  # noqa: ANN001, ANN201
  out = layer(h, attention_mask=mask, position_ids=pos, past_key_values=None,
              position_embeddings=pe)
  return out[0] if isinstance(out, tuple) else out


def project(taps: list[torch.Tensor], norm_w: torch.Tensor, proj_w: torch.Tensor,
            proj_b: torch.Tensor) -> torch.Tensor:
  """Exactly what Ideogram does: stack taps (tap index fastest), RMS norm, linear."""
  x = torch.stack([t.float() for t in taps], dim=-1).reshape(taps[0].shape[0], -1)
  x = F.rms_norm(x, (x.shape[-1],), norm_w.float(), 1e-6)
  return x @ proj_w.float().T + proj_b.float()


def tap_shares(taps: list[torch.Tensor], norm_w, proj_w) -> list[float]:  # noqa: ANN001
  """Share of the projected output (L2, summed over tokens) coming from each tap."""
  x = torch.stack([t.float() for t in taps], dim=-1).reshape(taps[0].shape[0], -1)
  inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
  wn = proj_w.float() * norm_w.float()[None]
  k = len(taps)
  parts = [((x[:, i::k] * inv) @ wn[:, i::k].T).norm() for i in range(k)]
  tot = sum(p.item() for p in parts)
  return [p.item() / tot for p in parts]


def err(ref: torch.Tensor, got: torch.Tensor) -> dict[str, float]:
  rel = ((got - ref).norm() / ref.norm()).item()
  cos = F.cosine_similarity(got, ref, dim=-1)
  return {"rel_l2": rel, "cos_mean": cos.mean().item(), "cos_min": cos.min().item()}


# ------------------------------------------------------------------------------------ main
def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--repo", default=REPO)
  ap.add_argument("--local", help="local folder with the repo layout instead of HTTP")
  ap.add_argument("--out", default="results/stage-12/probe.json")
  ap.add_argument("--quick", action="store_true")
  ap.add_argument("--threads", type=int, default=0)
  ap.add_argument("--skip-speed", action="store_true")
  args = ap.parse_args()
  token = os.environ.get("HF_TOKEN")
  if not token:
    from huggingface_hub import get_token
    token = get_token()  # ~/.cache/huggingface/token after `hf auth login`
  if args.threads:
    torch.set_num_threads(args.threads)
  torch.manual_seed(0)
  t_start = time.time()
  report: dict = {"repo": args.repo, "taps": TAPS, "threads": torch.get_num_threads(),
                  "torch": torch.__version__}

  tc = text_config(args.repo, args.local, token)
  te = find_te_checkpoint(args.repo, args.local, token)
  n_layers = tc.num_hidden_layers
  report["text_config"] = {k: getattr(tc, k, None) for k in (
    "num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
    "num_key_value_heads", "head_dim", "vocab_size", "tie_word_embeddings")}

  # 1. sizes
  groups: dict[str, int] = {}
  for k in te.keys():
    g = ("vision tower" if "visual" in k else "embed_tokens" if "embed_tokens" in k
         else "decoder layers" if ".layers." in k else "lm_head" if "lm_head" in k else "other")
    groups[g] = groups.get(g, 0) + te.nbytes(k)
  report["sizes_bytes"] = groups
  print("sizes (GB):", {k: round(v / 1e9, 2) for k, v in groups.items()}, flush=True)

  # tokenizer + prompts, chat-wrapped exactly like the pipeline
  from transformers import AutoTokenizer
  tok = (AutoTokenizer.from_pretrained(os.path.join(args.local, "tokenizer")) if args.local
         else AutoTokenizer.from_pretrained(args.repo, subfolder="tokenizer", token=token))
  prompts = PROMPTS[:4] if args.quick else PROMPTS
  ids = [tok(f"<|im_start|>user\n{p}<|im_end|>\n", return_tensors="pt",
             add_special_tokens=False)["input_ids"][0] for p in prompts]
  report["prompt_tokens"] = [len(x) for x in ids]

  # transformer's llm_cond_norm / llm_cond_proj (the only consumer of the text features)
  tr = open_checkpoint(args.repo, TR_INDEX, args.local, token)
  norm_w = tr.get(find_key(tr, "llm_cond_norm.weight"))
  proj_w = tr.get(find_key(tr, "llm_cond_proj.weight")).float()
  proj_b = tr.get(find_key(tr, "llm_cond_proj.bias"))
  k = len(TAPS)
  blk = [(proj_w[:, i::k] * norm_w.float()[None, i::k]).norm().item() for i in range(k)]
  report["proj_block_norms"] = dict(zip(map(str, TAPS), blk))

  emb = te.get(find_key(te, "embed_tokens.weight"))
  variants = ["ref", "bf16"] + (["int8"] if args.quick else list(WEIGHT_VARIANTS))
  hidden = {v: [emb[x].float().unsqueeze(0) for x in ids] for v in variants}
  for x in hidden["bf16"]:
    x.data = x.to(torch.bfloat16)
  del emb
  taps: dict[str, list[list[torch.Tensor]]] = {v: [[] for _ in ids] for v in variants}
  pe32 = [rotary(tc, len(x), torch.float32) for x in ids]
  pe16 = [rotary(tc, len(x), torch.bfloat16) for x in ids]
  speed: dict[str, dict[int, float]] = {}

  for i in range(n_layers):
    t0 = time.time()
    keys = layer_keys(te, i)
    state = {name: te.get(key).float() for name, key in keys.items()}
    t_load = time.time() - t0
    for v in variants:
      if v == "ref":
        layer, dtype = build_layer(tc, i, state, torch.float32), torch.float32
      elif v == "bf16":
        layer, dtype = build_layer(tc, i, state, torch.bfloat16), torch.bfloat16
      else:
        q = {n: (WEIGHT_VARIANTS[v](w) if w.dim() == 2 else w) for n, w in state.items()}
        layer, dtype = build_layer(tc, i, q, torch.float32), torch.float32
      with torch.inference_mode():
        for j in range(len(ids)):
          (pe, pos) = pe16[j] if dtype == torch.bfloat16 else pe32[j]
          h = hidden[v][j]
          hidden[v][j] = run_layer(layer, h, pe, pos, causal(h.shape[1], dtype))
          if i in TAPS:
            taps[v][j].append(hidden[v][j][0].float().clone())
      del layer

    if i == 0 and not args.skip_speed:  # CPU speed of one decoder layer, synthetic lengths
      for name in ("fp32", "bf16", "int8-dynamic"):
        if name == "fp32":
          layer, dtype = build_layer(tc, i, state, torch.float32), torch.float32
        elif name == "bf16":
          layer, dtype = build_layer(tc, i, state, torch.bfloat16), torch.bfloat16
        else:
          layer = torch.ao.quantization.quantize_dynamic(
            build_layer(tc, i, state, torch.float32), {torch.nn.Linear}, dtype=torch.qint8)
          dtype = torch.float32
        speed[name] = {}
        for n in (32, 128, 320):
          (pe, pos) = rotary(tc, n, dtype)
          h = torch.randn(1, n, tc.hidden_size, dtype=dtype)
          with torch.inference_mode():
            run_layer(layer, h, pe, pos, causal(n, dtype))
            reps = 3
            t1 = time.time()
            for _ in range(reps):
              run_layer(layer, h, pe, pos, causal(n, dtype))
          speed[name][n] = (time.time() - t1) / reps
        del layer
      report["cpu_seconds_per_layer"] = speed
      report["cpu_seconds_all_layers_est"] = {
        name: {n: s * n_layers for n, s in d.items()} for name, d in speed.items()}
      print("cpu s/layer:", speed, flush=True)
    del state
    print(f"layer {i + 1}/{n_layers} done (load {t_load:.1f}s, total {time.time() - t_start:.0f}s)",
          flush=True)

  # 2/3. projected features and errors
  ref_proj = [project(t, norm_w, proj_w, proj_b) for t in taps["ref"]]
  shares = torch.tensor([tap_shares(t, norm_w, proj_w) for t in taps["ref"]]).mean(0)
  report["tap_share_of_output"] = dict(zip(map(str, TAPS), shares.tolist()))

  def agg(results: list[dict[str, float]]) -> dict[str, float]:
    return {"rel_l2_mean": sum(r["rel_l2"] for r in results) / len(results),
            "rel_l2_max": max(r["rel_l2"] for r in results),
            "cos_mean": sum(r["cos_mean"] for r in results) / len(results),
            "cos_min": min(r["cos_min"] for r in results)}

  errors = {}
  for v in variants[1:]:
    errors[v] = agg([err(r, project(t, norm_w, proj_w, proj_b))
                     for r, t in zip(ref_proj, taps[v])])
  for cut in (33, 30, 27, 24, 18):
    kept = [i for i in TAPS if i <= cut]
    last = kept.index(max(kept))
    res, res_zero = [], []
    for r, t in zip(ref_proj, taps["ref"]):
      reuse = [t[j] if TAPS[j] <= cut else t[last] for j in range(k)]
      zero = [t[j] if TAPS[j] <= cut else torch.zeros_like(t[0]) for j in range(k)]
      res.append(err(r, project(reuse, norm_w, proj_w, proj_b)))
      res_zero.append(err(r, project(zero, norm_w, proj_w, proj_b)))
    errors[f"cut-{cut} (reuse)"] = agg(res)
    errors[f"cut-{cut} (zero)"] = agg(res_zero)
    errors[f"cut-{cut} (reuse)"]["layers_kept"] = cut + 1
  report["errors_vs_fp32"] = errors
  report["seconds"] = time.time() - t_start
  for name, e in errors.items():
    print(f"{name:20s} rel_l2 {e['rel_l2_mean']:.4f} (max {e['rel_l2_max']:.4f})  "
          f"cos {e['cos_mean']:.5f} (min {e['cos_min']:.5f})")
  print("tap shares:", {t: round(s, 3) for t, s in report["tap_share_of_output"].items()})
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  with open(args.out, "w") as f:
    json.dump(report, f, indent=1)
  print("wrote", args.out)


if __name__ == "__main__":
  main()
