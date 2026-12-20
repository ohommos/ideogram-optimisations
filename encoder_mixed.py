"""Mixed-precision (Unsloth-style) quantization probe for Ideogram 4.6's Qwen3-VL text encoder.
CPU only. LOSSY by design: this measures how lossy.

Pass 1 (sensitivity): for every decoder layer and every part of it
  attn_qkv (q/k/v projections), attn_o, mlp_gate_up, mlp_down
quantize ONLY that part to int4 (groups of 128), run the layer on the reference input, and
measure how much its output moves, relative to what the layer adds to the residual stream.
That local error is weighted by how much of llm_cond_proj's output comes from taps at or
after the layer (an early error reaches more taps), giving one score per part.

Pass 2 (recipes): rank parts by score per byte saved, keep the most sensitive ones at int8
and put the rest at int4, for a few average bit budgets. Each recipe, plus uniform int4 and
int8 for comparison, is run end to end and scored on the projected 4608-wide features
against the fp32 reference, like encoder_probe.py.

Usage: python encoder_mixed.py --out results/stage-12/mixed.json [--prompts 12] [--threads 4]
Weights stream from Hugging Face (needs `hf auth login`), peak RAM ~4 GB.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

import encoder_probe as ep

GROUPS = {
  "attn_qkv": ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
  "attn_o": ("self_attn.o_proj.weight",),
  "mlp_gate_up": ("mlp.gate_proj.weight", "mlp.up_proj.weight"),
  "mlp_down": ("mlp.down_proj.weight",),
}
BITS = {"int4": 4 + 16 / 128, "int8": 8 + 16 / 4096}  # bits per weight incl. scales (approx)
BUDGETS = (4.5, 5.0, 6.0)


def quantize(state: dict[str, torch.Tensor], plan: dict[str, str]) -> dict[str, torch.Tensor]:
  """plan: group -> 'int4' | 'int8' | 'fp'. Norms and biases stay as they are."""
  out = dict(state)
  for g, names in GROUPS.items():
    mode = plan.get(g, "fp")
    if mode == "fp":
      continue
    for n in names:
      out[n] = ep.WEIGHT_VARIANTS[mode](state[n])
  return out


def stream(args, tc, te, ids, layer_fn) -> None:  # noqa: ANN001
  """Call layer_fn(i, state) for every decoder layer, weights read one layer at a time."""
  t0 = time.time()
  for i in range(tc.num_hidden_layers):
    state = {name: te.get(key).float() for name, key in ep.layer_keys(te, i).items()}
    layer_fn(i, state)
    del state
    print(f"  layer {i + 1}/{tc.num_hidden_layers} ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--repo", default=ep.REPO)
  ap.add_argument("--local")
  ap.add_argument("--out", default="results/stage-12/mixed.json")
  ap.add_argument("--prompts", type=int, default=12, help="prompts used for sensitivity")
  ap.add_argument("--threads", type=int, default=0)
  ap.add_argument("--sensitivity", help="reuse pass-1 results from this json, skip pass 1")
  args = ap.parse_args()
  if args.threads:
    torch.set_num_threads(args.threads)
  token = os.environ.get("HF_TOKEN")
  if not token and not args.local:
    from huggingface_hub import get_token
    token = get_token()

  tc = ep.text_config(args.repo, args.local, token)
  te = ep.find_te_checkpoint(args.repo, args.local, token)
  from transformers import AutoTokenizer
  tok = (AutoTokenizer.from_pretrained(os.path.join(args.local, "tokenizer")) if args.local
         else AutoTokenizer.from_pretrained(args.repo, subfolder="tokenizer", token=token))
  all_ids = [tok(f"<|im_start|>user\n{p}<|im_end|>\n", return_tensors="pt",
                 add_special_tokens=False)["input_ids"][0] for p in ep.PROMPTS]
  # sensitivity on an even spread of the prompt list (short, long, Arabic)
  step = max(1, len(all_ids) // args.prompts)
  sens_ids = all_ids[::step][: args.prompts]

  tr = ep.open_checkpoint(args.repo, ep.TR_INDEX, args.local, token)
  norm_w = tr.get(ep.find_key(tr, "llm_cond_norm.weight"))
  proj_w = tr.get(ep.find_key(tr, "llm_cond_proj.weight")).float()
  proj_b = tr.get(ep.find_key(tr, "llm_cond_proj.bias"))
  emb = te.get(ep.find_key(te, "embed_tokens.weight"))
  report: dict = {"budgets": BUDGETS, "groups": list(GROUPS), "sens_prompts": len(sens_ids),
                  "eval_prompts": len(all_ids)}
  n_layers = tc.num_hidden_layers
  param_count: dict[str, int] = {}

  # ---------------------------------------------------------------- pass 1: sensitivity
  if args.sensitivity:
    with open(args.sensitivity) as f:
      prev = json.load(f)
    local = {int(k): v for k, v in prev["local_error"].items()}
    shares = prev["tap_shares"]
    param_count = prev["param_count"]
  else:
    print("pass 1: sensitivity", flush=True)
    hidden = [emb[x].float().unsqueeze(0) for x in sens_ids]
    pes = [ep.rotary(tc, len(x), torch.float32) for x in sens_ids]
    local: dict[int, dict[str, float]] = {}
    tap_states: list[list[torch.Tensor]] = [[] for _ in sens_ids]

    def sens_layer(i: int, state: dict[str, torch.Tensor]) -> None:
      if not param_count:
        for g, names in GROUPS.items():
          param_count[g] = sum(state[n].numel() for n in names)
      ref = ep.build_layer(tc, i, state, torch.float32)
      outs = []
      with torch.inference_mode():
        for j, h in enumerate(hidden):
          pe, pos = pes[j]
          outs.append(ep.run_layer(ref, h, pe, pos, ep.causal(h.shape[1], torch.float32)))
      del ref
      local[i] = {}
      for g in GROUPS:
        layer = ep.build_layer(tc, i, quantize(state, {g: "int4"}), torch.float32)
        num = den = 0.0
        with torch.inference_mode():
          for j, h in enumerate(hidden):
            pe, pos = pes[j]
            o = ep.run_layer(layer, h, pe, pos, ep.causal(h.shape[1], torch.float32))
            num += (o - outs[j]).pow(2).sum().item()
            den += (outs[j] - h).pow(2).sum().item()
        local[i][g] = (num / max(den, 1e-30)) ** 0.5
        del layer
      for j in range(len(hidden)):
        hidden[j] = outs[j]
        if i in ep.TAPS:
          tap_states[j].append(outs[j][0].clone())

    stream(args, tc, te, sens_ids, sens_layer)
    shares = torch.tensor([ep.tap_shares(t, norm_w, proj_w) for t in tap_states]).mean(0).tolist()
    del hidden, tap_states

  # propagation weight: share of the output coming from taps at or after layer i
  reach = [sum(s for t, s in zip(ep.TAPS, shares) if t >= i) for i in range(n_layers)]
  score = {(i, g): local[i][g] * reach[i] for i in range(n_layers) for g in GROUPS}
  report.update(local_error={str(i): local[i] for i in range(n_layers)}, tap_shares=shares,
                reach=reach, param_count=param_count)
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  with open(args.out, "w") as f:
    json.dump(report, f, indent=1)

  # ---------------------------------------------------------------- recipes
  total = n_layers * sum(param_count.values())
  ranked = sorted(score, key=lambda k: score[k] / param_count[k[1]], reverse=True)
  recipes: dict[str, dict[int, dict[str, str]]] = {
    "int4": {i: {g: "int4" for g in GROUPS} for i in range(n_layers)},
    "int8": {i: {g: "int8" for g in GROUPS} for i in range(n_layers)},
  }
  recipe_bits = {"int4": BITS["int4"], "int8": BITS["int8"]}
  for budget in BUDGETS:
    plan = {i: {g: "int4" for g in GROUPS} for i in range(n_layers)}
    bits = BITS["int4"]
    for (i, g) in ranked:
      extra = (BITS["int8"] - BITS["int4"]) * param_count[g] / total
      if bits + extra > budget:
        continue
      plan[i][g] = "int8"
      bits += extra
    name = f"mixed-{budget:g}b"
    recipes[name] = plan
    recipe_bits[name] = bits
  # naive rule of thumb at the 5-bit budget for comparison: first and last layers int8
  naive = {i: {g: "int4" for g in GROUPS} for i in range(n_layers)}
  bits, lo, hi = BITS["int4"], 0, n_layers - 1
  per_layer = (BITS["int8"] - BITS["int4"]) / n_layers
  while bits + per_layer <= 5.0 and lo <= hi:
    for i in {lo, hi}:
      if bits + per_layer <= 5.0 and naive[i]["attn_o"] == "int4":
        naive[i] = {g: "int8" for g in GROUPS}
        bits += per_layer
    lo, hi = lo + 1, hi - 1
  recipes["edges-int8-5b"] = naive
  recipe_bits["edges-int8-5b"] = bits
  report["recipes"] = {n: {str(i): p for i, p in r.items()} for n, r in recipes.items()}
  report["recipe_bits"] = recipe_bits

  # ---------------------------------------------------------------- pass 2: end to end
  print("pass 2: recipes", list(recipes), flush=True)
  variants = ["ref", *recipes]
  hidden2 = {v: [emb[x].float().unsqueeze(0) for x in all_ids] for v in variants}
  pes2 = [ep.rotary(tc, len(x), torch.float32) for x in all_ids]
  taps2: dict[str, list[list[torch.Tensor]]] = {v: [[] for _ in all_ids] for v in variants}
  del emb

  def eval_layer(i: int, state: dict[str, torch.Tensor]) -> None:
    for v in variants:
      st = state if v == "ref" else quantize(state, recipes[v][i])
      layer = ep.build_layer(tc, i, st, torch.float32)
      with torch.inference_mode():
        for j in range(len(all_ids)):
          pe, pos = pes2[j]
          h = hidden2[v][j]
          hidden2[v][j] = ep.run_layer(layer, h, pe, pos, ep.causal(h.shape[1], torch.float32))
          if i in ep.TAPS:
            taps2[v][j].append(hidden2[v][j][0].clone())
      del layer, st

  stream(args, tc, te, all_ids, eval_layer)
  ref_proj = [ep.project(t, norm_w, proj_w, proj_b) for t in taps2["ref"]]
  errors = {}
  for v in recipes:
    res = [ep.err(r, ep.project(t, norm_w, proj_w, proj_b)) for r, t in zip(ref_proj, taps2[v])]
    errors[v] = {"bits": recipe_bits[v],
                 "rel_l2_mean": sum(r["rel_l2"] for r in res) / len(res),
                 "rel_l2_max": max(r["rel_l2"] for r in res),
                 "cos_mean": sum(r["cos_mean"] for r in res) / len(res),
                 "cos_min": min(r["cos_min"] for r in res)}
    e = errors[v]
    print(f"{v:16s} {e['bits']:.2f} bits  rel_l2 {e['rel_l2_mean']:.4f} (max {e['rel_l2_max']:.4f})"
          f"  cos {e['cos_mean']:.5f} (min {e['cos_min']:.5f})", flush=True)
  report["errors_vs_fp32"] = errors
  top = sorted(score.items(), key=lambda kv: kv[1], reverse=True)[:12]
  report["most_sensitive"] = [{"layer": i, "group": g, "score": s} for (i, g), s in top]
  print("most sensitive:", [(i, g, round(s, 4)) for (i, g), s in top], flush=True)
  with open(args.out, "w") as f:
    json.dump(report, f, indent=1)
  print("wrote", args.out)


if __name__ == "__main__":
  main()
