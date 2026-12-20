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

TurboTime LoRA (`akhaliq/Ideogram-4.6-dev-TurboTime`) has a **non-commercial** licence: test only.

## Setup

Secrets live in Modal (`huggingface`, `ideogram-api`) and in a `.env` next to `tester_server.py`
(chmod 600). They are never committed. See the docstrings at the top of `modal_app.py` and
`tester_server.py`.
