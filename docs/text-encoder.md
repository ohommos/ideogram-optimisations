# Text encoder (Qwen3-VL 8B): what can be trimmed

Stages 12-14. Ideogram 4.6 Dev uses Qwen3-VL-8B as its text encoder: ~16.3 GB in bf16, about half
of every variant's weights and of the GPU snapshot. Since stage 9 it only runs on the text
tokens and takes ~0.03 s per request on an H100, so the question is memory, restore time and
where it runs, not speed.

## What the image model actually reads

- Prompt is wrapped as `<|im_start|>user\n{prompt}<|im_end|>\n` (plus `<|im_start|>assistant\n`
  without reference images). Only token ids go in; **the vision tower is never used**.
- Ideogram taps the hidden state after decoder layers **0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30,
  33 and 35** (of 36), concatenates them (13 x 4096 = 53248 per token), applies one RMSNorm and
  one linear layer down to 4608 (`llm_cond_norm`, `llm_cond_proj`). That projection is the only
  way text reaches the image model.
- Because the last tap is the final layer, **every layer is needed**. Share of the projected
  output per tap (stage 12, 24 Sitra-style prompts): 0: 12%, 3: 11%, 6: 6%, 9: 6%, 12: 8%,
  15: 11%, 18: 9%, 21: 12%, 24: 8%, 27: 6%, 30: 5%, 33: 5%, 35: 3%. Early layers matter most.
- Prompts are short: 9-73 tokens with the chat wrapper, median ~17.

## Sizes (from the weight files, `results/stage-12/sizes.json`)

| Checkpoint | Total | Decoder layers | Word table | Vision tower (unused) |
|---|---|---|---|---|
| bf16 | 16.29 GB | 13.89 GB | 1.24 GB | 1.15 GB |
| fp8 | 8.78 GB | 6.95 GB | 1.24 GB (bf16) | 0.58 GB |
| nf4 | 5.48 GB | 3.91 GB | 1.24 GB (bf16) | 0.33 GB |
| Comfy int8 | 9.35 GB | 6.95 GB | 0.62 GB (int8) | 1.15 GB (+0.62 GB unused output head) |

Lossless trims: drop the vision tower, and keep the word table in CPU RAM (a lookup per token).
On bf16 that is **2.4 GB less GPU memory** with identical output.

## Lossy options (stage 12, error of the 4608-wide projected features vs fp32)

| Option | Mean error | Worst cosine | Note |
|---|---|---|---|
| bf16 (what runs today) | 0.6% | 0.996 | the noise level we already accept |
| int8 weights, per row | 1.4% | 0.997 | best lossy option; halves the layers to 6.95 GB |
| fp8 weights (like Ideogram's fp8) | 2.2% | 0.962 | |
| int4 weights, groups of 128 | 12.6% | 0.628 | one prompt badly off: needs mixed precision |
| drop layers 34-35 (reuse layer 33) | 10.5% | 0.986 | as bad as int4 for 2 layers saved |
| drop layers 31-35 | 34% | | ruled out |

Feature error is a proxy; whether a few percent changes an image needs a GPU check. The mixed
int4/int8 recipe probe (`encoder_mixed.py`) was written and tested but its run was stopped when
the work moved to lossless options only.

## Split deployment (stage 13, `results/stage-13/`)

Qwen in its own container, image model alone on the H100, both cold-started at the same moment.
The encoder asked for L4 first; Modal had no L4 capacity (first attempt timed out), so it now
falls back L4 -> A10G -> L40S and got an A10 every time.

- H100 memory: **35.06 GB with the encoder, 18.75 GB without**; snapshot estimate 25.6 GB.
  Peak during a 2K edit 28.2 GB, so the image model alone would fit 40-48 GB GPUs.
- Encoder container (A10): 15.1 GB on the GPU, load 15.5 s, restore ready in 5.4-9.3 s.
- Cold requests: 15.8 and 19.9 s end to end; image container ready in 5.8-6.9 s (stage 10's
  single-container restores: 7.3 and 21.7 s, a different request).
- But the image side then waits **1.6-5 s for the text** (encoding itself 0.05 s; features are
  1.7 MB). That is Modal's call overhead (spawn + `FunctionCall.get`), and it eats the
  restore saving. Next step if pursued: pass features over a direct connection between the two
  containers instead of a function-call result.
- Output: the same image on all 7 calls; vs the stage-9 best output mean 0.22/255, max 9
  (rounding: encoder on another GPU type).
- GPU cost per request $0.012-0.026. Test cost $1.27 including the failed L4 attempt.

## CPU (stage 14 on Modal, stage 12 on the VPS)

- Modal CPU container, 8 cores, bf16 (lossless): ~3 s for a typical prompt, 0.17 s per token,
  12.5 s for 73 tokens. Modal's hosts had AVX2 / AVX-512 but no AMX and no AVX-512 BF16.
- VPS (4 vCPU EPYC, AVX2): 320 tokens ~35 s fp32, ~20 s int8.
- A CPU encoder would only be fast on a Xeon with AMX (estimate 0.3-0.6 s for a typical prompt
  on 8 cores, untested). AWS c7i.4xlarge: $0.71/h on demand, ~$0.31/h spot, i.e. ~$220-520 a
  month always on, which only pays off with steady traffic.
