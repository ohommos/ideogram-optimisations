# Snapshot restores on Modal

How cold starts work for the Ideogram classes, what stage 10 changed, and what is left to try.
Measurements are from H100, bf16-opt, 2048x2048 text-to-image, December 2026.

## How a GPU memory snapshot works

Modal GPU memory snapshots are an alpha feature (`enable_memory_snapshot=True` plus
`experimental_options={"enable_gpu_snapshot": True}`).

- Everything in `@modal.enter(snap=True)` runs once. Then NVIDIA's checkpoint API copies GPU
  memory and CUDA state into host memory, and Modal snapshots the whole container's memory:
  **every process** in it, and the GPU contents. A restore reverses this: host memory first,
  then the driver copies the GPU memory back. ([Modal blog][blog-gpu])
- Snapshots are stored uncompressed, and restore speed depends on which cache holds them:
  page cache 10 to 40 GiB/s, local SSD 4 GiB/s, zone cache 10 GiB/s, regional storage 3 to
  10 GiB/s with high latency. ([Modal blog][blog-serverless])
- Modal keeps 2 to 3 snapshots per GPU type, tied to the machine type that made them. Every
  deploy with new code or config makes all of the app's snapshots obsolete, and Modal also
  re-takes them after platform updates. ([Modal guide][guide])
- `gpu="H100"` can run on an H200 at the same price, and that needs its own snapshots;
  `gpu="H100!"` prevents it. ([GPU guide][gpu])

## Where a cold start's time goes

| Stage | Time | Notes |
|---|---|---|
| Finding an H100 and starting the container | 1 to 5 s, sometimes much more | Not measured separately |
| Bringing the snapshot into host memory | most of the restore | About 42 GB: 36 GB of GPU memory, 6.4 GB of host memory |
| Copying the GPU memory back | 2 to 4 s | PCIe is fast compared with storage |
| `snap=False` hook | about 0 s | Only records a timestamp |
| Request to image | about 11 to 12 s | 10 to 11 s inference |

Measured end to end: ready at 7 to 24 s, image at 19 to 36 s. A snapshot build (first calls
after a deploy) takes about 2 minutes: 62 s to load weights, 20 s compile and warm-up, a
timed 2K run, then the snapshot.

What sits in the 36 GB of GPU memory (bf16): image model 18.6 GB, Qwen3-VL text encoder
17.5 GB, VAE 0.34 GB. The text encoder is about half the weights in every variant.

## Stage 10: close torch.compile's helper processes

`torch.compile` (Inductor) compiles kernels in a pool of helper processes that stays alive
afterwards. Because a snapshot captures every process, they were saved and restored every time.

`snapshot_trim.shutdown_compile_helpers()` closes the pool at the end of the `snap=True` step
and sets Inductor to compile in-process from then on, so a rare later recompile doesn't start
a new pool after a restore. `snapshot_trim.memory_report()` logs processes, container memory
and GPU memory at that moment. `Bf16Opt` in `modal_app.py` now does both, and the result is in
its build report (`compile_helpers`, `memory_at_snapshot`). It takes effect on the next deploy.

Use it in any class that compiles before its snapshot:

```python
@modal.enter(snap=True)
def load(self):
  ...  # load, compile, warm up
  torch.cuda.synchronize()
  torch.cuda.empty_cache()
  import snapshot_trim
  report["compile_helpers"] = snapshot_trim.shutdown_compile_helpers()
```

Results (separate test app `ideogram46-restore-lab`, `restore_lab.py`; raw data in
`results/stage-10/`):

| | Before closing | After closing |
|---|---|---|
| Processes in the container | 20 (18 helpers) | 2 (0 helpers) |
| Container memory | 6.92 GB | 6.42 GB |
| GPU memory | 36.04 GB | 36.04 GB |

- About 0.5 GB less to snapshot, roughly 1% of the total. The helpers showed 17.3 GB resident,
  but most of it is memory shared with the main process.
- Two restores: ready at 21.7 s and 7.3 s (24.1 s before the change). Restore time varies a
  lot between runs, and a 1% smaller snapshot should save well under a second, so these two
  runs don't show the gain. It is small but free and adds up over many cold starts.
- Output unchanged: the same image hash on every call. No helpers were running after a restore,
  and none started after a request.
- CPU check: `python test_snapshot_trim.py` (with a forced 4-thread pool, it closes the helper,
  output stays identical, and a recompile starts no new helpers).
- Cost of the run: $0.36.

Measurement notes: inside Modal's sandbox, the per-process "anonymous memory" reads 0, so
`memory_report()` uses the container's total memory (`cgroup_memory_gb`) for the size estimate.

## Next ideas, ranked

All lossless: same weights, same maths.

1. **Idle window close to the restore time** (about 20 s instead of 2 s) when requests come in
   bursts: a request within that window skips the restore. Can be changed live with
   `update_autoscaler`.
2. **`gpu="H100!"` while testing**: avoids extra H200 snapshot builds after each deploy and
   gives clean H100 timings.
3. **One Modal app per variant**, so a deploy doesn't wipe every variant's snapshots.
4. **Move the text encoder to its own container** (L4 is the cheapest Modal GPU that fits it in
   bf16). The H100 snapshot drops from about 36 to about 19 GB of GPU memory, and both
   containers restore in parallel. Since the stage 9 text trim, the encoder only needs the
   prompt text. Costs one extra network hop per request, and outputs can differ in the last
   bits when the encoder runs on a different GPU.
5. **Lossless weight compression (DFloat11)**: bit-identical bf16 weights at about 70% size.
   Unproven for Ideogram and with torch.compile.

[blog-gpu]: https://modal.com/blog/gpu-mem-snapshots
[blog-serverless]: https://modal.com/blog/truly-serverless-gpus
[guide]: https://modal.com/docs/guide/memory-snapshots
[gpu]: https://modal.com/docs/guide/gpu
