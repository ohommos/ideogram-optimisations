# Ideogram 4.6 Dev: cheap self-hosting and lossless speedups

Self-hosting Ideogram 4.6 Dev (9.3B, open weights) on Modal serverless GPUs with scale to zero.
The main workload is 2K edits of photos of people. Magic prompt is off.

Main report (all stages, costs, hosting research): https://claude.ai/artifact/JWf7jpZGDf968LvwJ6azbY

Every optimisation stage is one commit with an annotated tag (`stage-N-...`). Results for a
stage (images, `summary.json`, timing logs) go under `results/stage-N/`. Every test run keeps the
input photo next to its outputs and compares each output with that stage's baseline output
(`index.html`, difference maps), so a speedup only counts if the edit still works.

## Layout

| File | What it is |
|---|---|
| `modal_app.py` | Modal app: GPU classes (bf16, fp8, nf4, int8, bf16-opt) with token-checked `generate` endpoints, plus one-off test functions |
| `engine.py` | Ideogram pipeline wrapper (bf16/fp8/nf4) and snapshot warm-up |
| `engine_comfy.py` | ComfyUI wrapper for the int8 weights |
| `turbo_opt.py` | Mask-free attention, attention-kernel pick, per-block `torch.compile`, LoRA merge, phase timing |
| `small_wins.py` | Per-request cache of timestep-independent projections; skips the last block's discarded work |
| `text_trim.py`, `fast_snapback.py`, `stage9_app.py` | Text encoder on text tokens only; snapback cropped to the edited area; separate Modal test app |
| `test_turbo_opt.py`, `test_small_wins.py`, `test_text_trim.py`, `test_fast_snapback.py` | CPU equivalence checks (no GPU needed) |
| `snapshot_trim.py`, `restore_lab.py`, `test_snapshot_trim.py` | Closes torch.compile helper processes before a GPU snapshot and logs memory; separate Modal test app for cold-restore timing; CPU check |
| `docs/snapshot-restores.md` | How snapshot restores work, where cold-start time goes, stage 10 results, next ideas |
| `stage11_opts.py`, `stage11_app.py`, `test_stage11_opts.py` | Stage 11 options (measured, not adopted), their test app and CPU check |
| `encoder_probe.py`, `encoder_mixed.py`, `test_encoder_probe.py` | Stage 12: CPU probe of the Qwen3-VL text encoder (what the image model reads, size per part, quantize / layer-cut error, CPU speed); mixed int4/int8 recipe probe (written, run stopped) |
| `split_text.py`, `split_app.py`, `test_split_text.py` | Stage 13: text encoder in its own container (encoder GPU + H100 image model, parallel cold starts), separate app `ideogram46-split`; CPU check |
| `cpu_encoder_app.py` | Stage 14: lossless bf16 encoder on a Modal CPU container |
| `gpu_bench_app.py` | Final12 stack on L40S, A100 80GB, B200 and H100 with compile and GPU snapshots: cold starts and warm 2K edits per GPU, separate app `ideogram46-gpubench` |
| `docs/text-encoder.md` | Text encoder findings (stages 12-14) and options |
| `make_stage_page.py` | Builds `results/stage-N/index.html`: input, outputs, x10 difference maps vs the baseline, timings |
| `tester_server.py`, `tester.html` | Password-protected tester page, hosted on the VPS (not on Modal) |
| `runpod_handler.py`, `Dockerfile` | Early RunPod worker (not used since) |

## Stages (H100, 2K edit unless noted)

| Tag | Change | Result |
|---|---|---|
| stage-1-first-deploy | Four variants on H100 | 2K edit: bf16 16.2 s, int8 11.3 s |
| stage-2-snapshots / stage-3-snapshot-warmup | GPU memory snapshots | Settled cold start 9 to 22 s (alpha feature, outliers) |
| stage-4-vps-ui | Tester page on the VPS, Modal GPU-only | Less non-GPU spend |
| stage-5-bf16-opt | Mask-free attention + per-block compile | 12 steps 13.38 s -> 8.02 s; 2048x2048 21 s -> 9.9 s; output unchanged |
| stage-6-turbo-wholegraph | TurboTime LoRA, whole-graph compile, CUDA graphs | Turbo 4 steps 3.55 s, 8 steps 5.82 s; whole-graph/CUDA graphs no gain |
| stage-7-fa3-small-wins | FlashAttention 3, cached projections, last-block skip | All combined: 12 steps 7.99 -> 7.62 s (-4.6%), Turbo 4 3.57 -> 3.41 s, Turbo 8 5.81 -> 5.52 s. Cache and skip pixel-identical; FA3 rounding only (mean 0.24/255) |
| stage-8-idle-2s | 2 s idle on all functions (code value; applied live to deployed classes via `update_autoscaler`, no redeploy); `shutdown_after` helper for new classes | snapshots kept. Note: the live override is reset by a deploy; the code value (2 s) now matches, so it persists |
| stage-9-text-trim-snapback | Text encoder runs on the text tokens only (`text_trim.py`), snapback only on the edited area (`fast_snapback.py`); test app `stage9_app.py` | On top of stage 7: 12 steps 7.64 -> 6.88 s (-9.9%), Turbo 8 5.54 -> 4.78 s (-13.7%). Text encoding 0.69 -> 0.03 s (rounding only: mean 0.2/255). Snapback 0.31 -> 0.24 s on this photo, pixel-identical |
| stage-10-compile-helpers | Close torch.compile helper processes before the snapshot (`snapshot_trim.py`, now in `Bf16Opt`; tested in `restore_lab.py`); see `docs/snapshot-restores.md` | 18 helpers closed, host memory 6.92 -> 6.42 GB (~1% of a ~42 GB snapshot); restores 21.7 s and 7.3 s vs 24.1 s before, within normal variation; output identical. Harmless, not a real speed-up |
| stage-11-small-options | Text projection on text rows only, fused MLP input matmul, compiled channels-last VAE decoder, max-autotune blocks, PNG level (`stage11_opts.py`, test app `stage11_app.py`) | **No real gain**: every option within ±3% of stage 9 (separate run) (12 steps 6.77 s, Turbo 8 4.75 s). Fused MLP 0.19 s slower (pixel-identical); autotune picks the default matmuls (+0.04 s, +51 s compile). VAE compile: decode 0.19 -> 0.14 s and 2.5 GB less peak, lost in the noise. Output encoding matters more: PNG 0.86 s, PNG level 1 0.21 s, JPEG 0.01 s. Not adopted |

| stage-12-encoder-probe | CPU-only probe of Qwen3-VL (`encoder_probe.py`, on the VPS); see `docs/text-encoder.md` | Image model reads 13 hidden states spread over **all 36 layers** (0, 3, ..., 33, 35), so no layer can be dropped losslessly; cutting the last 3 adds ~10% feature error. Vision tower (1.15 GB bf16) is never used. Feature error vs fp32: bf16 0.6% (today), int8 1.4%, fp8 2.2%, int4 12.6% (all quantized options **lossy**) |
| stage-13-split-encoder | Qwen in its own container (fallback L4 / A10G / L40S, got A10), image model alone on H100, both cold-started in parallel (`split_app.py`) | **H100 memory 35.1 -> 18.8 GB** (snapshot ~26 GB). Cold request 15.8-19.9 s end to end (image container ready 5.8-6.9 s, encoder 5.4-9.3 s), but waiting for the text costs 1.6-5 s (Modal call overhead; encoding itself 0.05 s), so **no latency gain yet**. Output rounding only vs stage 9 (mean 0.22/255). $0.012-0.026 per request. Total $1.27 (incl. a first attempt that got no L4) |
| stage-14-cpu-encoder | Lossless bf16 encoder on a Modal CPU container, 8 cores (`cpu_encoder_app.py`) | **~3 s per typical prompt** (0.17 s per token; 7.6-12.5 s for 45-73 tokens) vs 0.03 s on the GPU. Modal's hosts showed no AMX / AVX-512 BF16. CPU only makes sense on an AMX Xeon (untested, outside Modal). $0.09 |

## Final deployment (app `ideogram46-final`, `final_app.py`)

Two standalone endpoints, one H100 each, text encoder in the same container, all lossless stages 5-10, GPU snapshots, 2 s idle, password in the JSON body (`token`, Modal secret `ideogram-api`). 20 freely licensed photos (`final-photos/manifest.json`) through each on one warm container; report in `results/final/` and https://claude.ai/artifact/3MYgYBtWZfik2ZaS6toeCy.

| Endpoint | Warm 2K edit median (min-max) | Cold restore end to end | Batch 1 / 2 / 3 / 4, s per image | Peak GPU GB (batch 1-4) |
|---|---|---|---|---|
| `Final12` (12 steps, no LoRA) | 6.95 s (6.78-12.47) | 27.1 s | 6.83 / 6.81 / 6.78 / 6.75 | 44.5 / 53.9 / 63.3 / 71.3 |
| `FinalTurbo8` (TurboTime, 8 steps, non-commercial) | 4.82 s (4.67-8.67) | 21.1 s | 4.79 / 4.72 / 4.63 / 4.61 | same |

Batching gains under 4%. Snapshot build (first cold start): 150 s / 133 s. A wrong token is refused only inside the GPU container (~10 s).

### Where a 2K edit's time goes now (stage 9, H100)

| Phase | 12 steps | Turbo 8 |
|---|---|---|
| Text encoding | 0.03 s | 0.03 s |
| Denoising (34 blocks per step) | ~6.4 s | ~4.35 s |
| VAE decode | 0.19 s | 0.19 s |
| Snapback (CPU) | 0.24 s | 0.24 s |
| **Total** | **6.88 s** | **4.78 s** |

The transformer runs at roughly 73% of the H100's bf16 peak, so further lossless gains inside the
blocks are small (stage 11 confirmed it: four more options gave nothing measurable). Return
images as JPEG: PNG encoding alone costs ~0.86 s. Stages 7, 9 and 11 are test code (`modal run`), and stage 10 is in `Bf16Opt`'s code but
not deployed. None of them is **in the deployed classes yet**: that needs a deploy, ideally as a separate Modal app so the other variants keep
their snapshots.

### Output checks per stage

Rule from stage 5 on: every stage saves the input photo, its output, and a pixel comparison
against the previous stage (same photo, seed and prompt). "Rounding" means a mean difference
of about 0.2 out of 255, the same as running the same code twice.

| Stage | Input + output saved | Compared with previous | Result |
|---|---|---|---|
| 1 first deploy | no (tester runs not saved) | no | not checked |
| 2-3 snapshots | no | no | not checked (no math change) |
| 4 VPS UI | no | no | not checked (no model change) |
| 5 bf16-opt | yes (`results/stage-5`) | yes (`pixel_diffs.json`, computed afterwards from saved images) | no mask: identical; compile: rounding (0.21) |
| 6 turbo / whole graph | yes | yes (`pixel_diffs.json`) | whole graph: rounding (0.22); CUDA graphs: identical |
| 7 FA3 + small wins | yes | yes | cache and skip identical; FA3 rounding (0.24) |
| 8 idle 2 s | n/a | n/a | settings only |
| 9 text trim + snapback | yes (`results/stage-9`, page with x10 difference maps) | yes | trim rounding (0.2); snapback identical |
| 10 compile helpers | no images, image hashes only | yes (same hash every call) | identical |
| 11 small options | yes (`results/stage-11`, page with x10 difference maps) | yes, vs the stage-9 stack in the same run | edit works in every output; fused MLP identical, others rounding (0.19-0.22) |
| 12 encoder probe | n/a (CPU, no images) | features vs fp32 reference | numbers only; lossy options flagged |
| 13 split encoder | yes (`results/stage-13`, page with x10 difference map) | yes, vs the stage-9 best output | edit works; rounding (0.22), same image on all 7 calls |
| 14 CPU encoder | n/a (encoder timing only) | n/a | timing only |

TurboTime LoRA (`akhaliq/Ideogram-4.6-dev-TurboTime`) has a **non-commercial** licence: test only.

## Setup

Secrets live in Modal (`huggingface`, `ideogram-api`) and in a `.env` next to `tester_server.py`
(chmod 600). They are never committed. See the docstrings at the top of `modal_app.py` and
`tester_server.py`.

## GPU comparison (`gpu_bench_app.py`, app `ideogram46-gpubench`, 2026-12-21)

Final12 stack (12 steps, 2K edit, compile, GPU snapshots), 20 photos warm, then a batch sweep until out of memory.

| GPU | Attention | Warm median (min-max) | GPU cost per image | Restore end to end | Largest batch (peak GB) | Batch effect |
|---|---|---|---|---|---|---|
| B200 | SDPA (FA4 needs flash-attn, not tested) | 3.66 s (3.57-6.54) | $0.0076 | 36 s, 45 s (one rebuild 76 s) | 14 (162.0) | 3.60 -> 3.51 s per image |
| H100 | FA3 | 7.03 s (6.88-12.57) | $0.0084 | 57 s, 16 s, 26 s | 4 (71.3) | 6.94 -> 6.85 s |
| A100 80GB | SDPA flash | 22.1 s (21.8-40.3) | $0.0165 | 56 s, 31 s (PCIe card rebuilt: 174 s) | 4 (71.3) | 21.98 -> 21.83 s |
| L40S 48GB | - | does not fit: snapshot build ran out of memory at the 2K warm-up | - | - | - | - |

Batching gives no per-image saving on any GPU. Each extra 2K image needs ~9 GB on top of ~35 GB. Modal's A100-80GB class can land on SXM4 or PCIe, each needing its own snapshot. Spend $4.35.
