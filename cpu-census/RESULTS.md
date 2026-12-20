# Modal CPU census — 2026-12-20

130 single-use CPU containers on Modal (workspace sitra-ai-main, no region pinned): 100 × 8 cores / 32 GB and
30 × 2 cores / 4 GB, in 5 waves 45 s apart. Raw data: `results/census-1797793985.jsonl` (full run),
`results/census-1797793942.jsonl` (3-container smoke test). Tables below come from `python3 analyze.py results/census-1797793985.jsonl`.

## Summary

- **5 CPU models, from 3 clouds.** 95% of containers were on Azure: AMD EPYC 7V73X (Zen 3 Milan-X, 63%)
  or AMD EPYC 9V33X (Zen 4 Genoa-X, 32%). The rest: GCP AMD EPYC 7B13 (Zen 3, 4%) and single AWS Intel
  Xeon 8275CL (Cascade Lake) / 8375C (Ice Lake) hosts.
- **No AMX anywhere.** No Sapphire Rapids / Emerald Rapids / Granite Rapids showed up in 130 draws.
- **bf16 is a lottery.** Only the 9V33X (Zen 4) has `avx512_bf16`. On it an 8-core container does ~2.9 TFLOPS bf16 on
  the encoder-shaped matmul, so a 320-token Qwen3-VL-8B text encode would take ~1.5 s. The Zen 3 parts (two thirds of draws)
  have no AVX-512 at all. There, torch bf16 matmul falls back to a ~1 GFLOPS slow path, which is what hung the first smoke test.
  fp32 on Zen 3 gets ~630 GFLOPS (encoder ≈ 7 s on 8 cores).
- **You can't choose.** With the same request in the same region (Azure us-east), 40 of 86 draws were 9V33X and 46 were 7V73X.
  The 7V73X draws all exited through Dulles IPs. The 9V33X draws mostly exited through Boydton (34), with 6 through Dulles.
  Pinning a region doesn't pin the CPU. In this sample, 9V33X only appeared in Azure us-east (plus 1 in Sydney), so a
  us-east pin would give about half Genoa-X. us-west, eu-west and ap-south were all Milan-X or older.
- **The CPU limit is soft.** Containers see 18 (2-core request) or 24 (8-core request) logical CPUs. There's no cgroup cpu.max inside gVisor,
  and STREAM / matmul numbers spread widely (e.g. 9V33X triad 75–277 GB/s), so noisy neighbours and bursting both show.
- **Memory type/speed can't be read.** gVisor blocks dmidecode (/dev/mem), DMI sysfs, EDAC and NUMA sizes. /proc/cpuinfo
  says `model name: unknown`, so the CPU names above come from running the CPUID instruction directly. Memory type is inferred
  from the CPU (Milan-X: DDR4-3200, 8 ch; Genoa-X: DDR5-4800, 12 ch). The visible MemTotal is the whole host VM's RAM:
  396 GiB for 7V73X hosts, which fits Azure HBv3 (448 GB), and 676 GiB for 9V33X hosts, which fits Azure HBv4/HX-family VMs.
- **Cold start:** spawn → result ~21–24 s median, of which ~13 s is the benchmark itself, so ~8–10 s of scheduling and
  container start with a cached image. Python import to call: 0.02 s.
- **Cost:** about $0.56 total in Modal CPU and memory: full run ≈ $0.42, smoke tests ≈ $0.14. Most of the smoke-test cost
  was the bf16 hang, with 2 × 8-core containers stuck ~11 min. 1748 in-container seconds in the full run.

## Script fixes made during the smoke test

1. The torch bf16 matmul on Zen 3 (no avx512_bf16) runs a ~1 GFLOPS single-thread fallback, and the first smoke test hung ~11 min.
   Torch benchmarks now run in a subprocess with a 90 s timeout. A small 512³ bf16 probe goes first, and the large bf16 runs are
   skipped (and extrapolated) if the probe is under 20 GFLOPS. Each matmul has a time budget. The function timeout was lowered from 600 to 240 s.
2. Added fp32 encoder-shape matmul + fp32 encoder estimate (the realistic path on Zen 3).
3. Added a raw-CPUID program (brand string, family/model/stepping, leaf 7 feature bits), because gVisor's /proc/cpuinfo hides the model name.
4. Added more host probes: full flag list, bogomips, vulnerabilities, /proc/cmdline, /proc/self/cgroup, cgroup file list,
   EDAC, hugepages, gVisor hint. Most come back empty or blocked under gVisor, which is recorded in the data.

Containers: **130** (Counter({'8c-32g': 100, '2c-4g': 30}))

## CPU models per shape

| shape | CPU (raw CPUID brand) | fam/model | count | avx512f | avx512_bf16 | amx_bf16 | torch capability |
|---|---|---|---|---|---|---|---|
| 2c-4g | AMD EPYC 7V73X 64-Core Processor | 25/1 | 20 | False | False | False | {'AVX2': 20} |
| 2c-4g | AMD EPYC 9V33X 96-Core Processor | 25/17 | 8 | True | True | False | {'AVX512': 8} |
| 2c-4g | AMD EPYC 7B13 | 25/1 | 1 | False | False | False | {'AVX2': 1} |
| 2c-4g | Intel(R) Xeon(R) Platinum 8275CL CPU @ 3.00GHz | 6/85 | 1 | True | False | False | {'AVX512': 1} |
| 8c-32g | AMD EPYC 7V73X 64-Core Processor | 25/1 | 62 | False | False | False | {'AVX2': 62} |
| 8c-32g | AMD EPYC 9V33X 96-Core Processor | 25/17 | 33 | True | True | False | {'AVX512': 33} |
| 8c-32g | AMD EPYC 7B13 | 25/1 | 4 | False | False | False | {'AVX2': 4} |
| 8c-32g | Intel(R) Xeon(R) Platinum 8375C CPU @ 2.90GHz | 6/106 | 1 | True | False | False | {'AVX512': 1} |

## Benchmarks per CPU model (median, min–max)

**[2c-4g] AMD EPYC 7V73X 64-Core Processor** — n=20, Zen 3 Milan-X (Azure HBv3-class, 3D V-Cache), DDR4-3200, 8 ch/socket

| metric | value |
|---|---|
| triad all-thr GB/s | 73.45 (34.6–134.7) |
| triad 1-thr GB/s | 29.15 (19.7–35.4) |
| latency ns | 109 (96.2–189.6) |
| fp32 2048 GF | 241.2 (135–258) |
| bf16 2048 GF | – |
| fp32 enc GF | 226.3 (130.6–241.5) |
| bf16 enc GF | – |
| bf16 512 probe GF | 1.2 (1–1.3) |
| est enc s bf16 | 3706.7 (3421.5–4448) |
| est enc s fp32 | 19.655 (18.42–34.06) |
| L-caches (sysfs) | {} |
| cpuinfo cache size | 8192 KB |
| MHz reported | 3096.02 (2934.09–3153.3) |
| visible CPUs (os.cpu_count) | {18: 20} |
| distinct boot_ids | 20 |

**[2c-4g] AMD EPYC 9V33X 96-Core Processor** — n=8, Zen 4 Genoa-X (Azure HBv4/HX-series part, 3D V-Cache), DDR5-4800, 12 ch/socket

| metric | value |
|---|---|
| triad all-thr GB/s | 84 (51.4–167.8) |
| triad 1-thr GB/s | 33.5 (22.8–36.1) |
| latency ns | 115.95 (99.4–147.9) |
| fp32 2048 GF | 276.65 (259.9–289.6) |
| bf16 2048 GF | 829.3 (775.7–847.8) |
| fp32 enc GF | 267.5 (237.1–287.8) |
| bf16 enc GF | 761.45 (713.5–791.1) |
| bf16 512 probe GF | 295.55 (261–422.7) |
| est enc s bf16 | 5.845 (5.62–6.23) |
| est enc s fp32 | 16.635 (15.46–18.76) |
| L-caches (sysfs) | {} |
| cpuinfo cache size | 8192 KB |
| MHz reported | 3700.1 (3691.64–3718.31) |
| visible CPUs (os.cpu_count) | {18: 8} |
| distinct boot_ids | 8 |

**[2c-4g] AMD EPYC 7B13** — n=1, Zen 3 Milan (GCP), DDR4-3200

| metric | value |
|---|---|
| triad all-thr GB/s | 71.8 (71.8–71.8) |
| triad 1-thr GB/s | 30 (30–30) |
| latency ns | 141.3 (141.3–141.3) |
| fp32 2048 GF | 214.6 (214.6–214.6) |
| bf16 2048 GF | – |
| fp32 enc GF | 230.6 (230.6–230.6) |
| bf16 enc GF | – |
| bf16 512 probe GF | 1.4 (1.4–1.4) |
| est enc s bf16 | 3177.1 (3177.1–3177.1) |
| est enc s fp32 | 19.29 (19.29–19.29) |
| L-caches (sysfs) | {} |
| cpuinfo cache size | 8192 KB |
| MHz reported | 2450 (2450–2450) |
| visible CPUs (os.cpu_count) | {18: 1} |
| distinct boot_ids | 1 |

**[2c-4g] Intel(R) Xeon(R) Platinum 8275CL CPU @ 3.00GHz** — n=1, 

| metric | value |
|---|---|
| triad all-thr GB/s | 49.3 (49.3–49.3) |
| triad 1-thr GB/s | 12.8 (12.8–12.8) |
| latency ns | 90.6 (90.6–90.6) |
| fp32 2048 GF | 591.3 (591.3–591.3) |
| bf16 2048 GF | 118.7 (118.7–118.7) |
| fp32 enc GF | 524.3 (524.3–524.3) |
| bf16 enc GF | 122.9 (122.9–122.9) |
| bf16 512 probe GF | 123.7 (123.7–123.7) |
| est enc s bf16 | 36.19 (36.19–36.19) |
| est enc s fp32 | 8.48 (8.48–8.48) |
| L-caches (sysfs) | {} |
| cpuinfo cache size | 8192 KB |
| MHz reported | 3599.95 (3599.95–3599.95) |
| visible CPUs (os.cpu_count) | {18: 1} |
| distinct boot_ids | 1 |

**[8c-32g] AMD EPYC 7V73X 64-Core Processor** — n=62, Zen 3 Milan-X (Azure HBv3-class, 3D V-Cache), DDR4-3200, 8 ch/socket

| metric | value |
|---|---|
| triad all-thr GB/s | 73.5 (51.3–114.8) |
| triad 1-thr GB/s | 27.35 (12.7–32.4) |
| latency ns | 100.1 (86.2–185.4) |
| fp32 2048 GF | 921.45 (432–1085.5) |
| bf16 2048 GF | – |
| fp32 enc GF | 626.95 (339.8–814.5) |
| bf16 enc GF | – |
| bf16 512 probe GF | 1.2 (1.1–1.4) |
| est enc s bf16 | 3706.7 (3177.1–4043.6) |
| est enc s fp32 | 7.095 (5.46–13.09) |
| L-caches (sysfs) | {} |
| cpuinfo cache size | 8192 KB |
| MHz reported | 3094.62 (2837.17–3298.27) |
| visible CPUs (os.cpu_count) | {24: 62} |
| distinct boot_ids | 62 |

**[8c-32g] AMD EPYC 9V33X 96-Core Processor** — n=33, Zen 4 Genoa-X (Azure HBv4/HX-series part, 3D V-Cache), DDR5-4800, 12 ch/socket

| metric | value |
|---|---|
| triad all-thr GB/s | 144.9 (74.7–276.8) |
| triad 1-thr GB/s | 34.4 (24.4–37.1) |
| latency ns | 119.9 (100.9–232.9) |
| fp32 2048 GF | 1130.3 (766.4–1263.1) |
| bf16 2048 GF | 3065.9 (2093–3341.3) |
| fp32 enc GF | 760.7 (448.3–911.3) |
| bf16 enc GF | 2914.5 (1793.4–3204) |
| bf16 512 probe GF | 234.3 (39.6–346.3) |
| est enc s bf16 | 1.53 (1.39–2.48) |
| est enc s fp32 | 5.85 (4.88–9.92) |
| L-caches (sysfs) | {} |
| cpuinfo cache size | 8192 KB |
| MHz reported | 3699.75 (2550.03–3811.73) |
| visible CPUs (os.cpu_count) | {24: 33} |
| distinct boot_ids | 33 |

**[8c-32g] AMD EPYC 7B13** — n=4, Zen 3 Milan (GCP), DDR4-3200

| metric | value |
|---|---|
| triad all-thr GB/s | 87.95 (78.3–105.1) |
| triad 1-thr GB/s | 28.65 (21.6–30.4) |
| latency ns | 123.65 (104.8–157.4) |
| fp32 2048 GF | 1005.35 (684.9–1048.5) |
| bf16 2048 GF | – |
| fp32 enc GF | 648.05 (474.1–695) |
| bf16 enc GF | – |
| bf16 512 probe GF | 1.35 (1.3–1.4) |
| est enc s bf16 | 3299.3 (3177.1–3421.5) |
| est enc s fp32 | 6.865 (6.4–9.38) |
| L-caches (sysfs) | {} |
| cpuinfo cache size | 8192 KB |
| MHz reported | 2450 (2449.99–2450) |
| visible CPUs (os.cpu_count) | {24: 4} |
| distinct boot_ids | 4 |

**[8c-32g] Intel(R) Xeon(R) Platinum 8375C CPU @ 2.90GHz** — n=1, 

| metric | value |
|---|---|
| triad all-thr GB/s | 130.9 (130.9–130.9) |
| triad 1-thr GB/s | 12.3 (12.3–12.3) |
| latency ns | 107.8 (107.8–107.8) |
| fp32 2048 GF | 2120.8 (2120.8–2120.8) |
| bf16 2048 GF | 499.9 (499.9–499.9) |
| fp32 enc GF | 1840 (1840–1840) |
| bf16 enc GF | 449.5 (449.5–449.5) |
| bf16 512 probe GF | 305.8 (305.8–305.8) |
| est enc s bf16 | 9.9 (9.9–9.9) |
| est enc s fp32 | 2.42 (2.42–2.42) |
| L-caches (sysfs) | {} |
| cpuinfo cache size | 8192 KB |
| MHz reported | 3500 (3500–3500) |
| visible CPUs (os.cpu_count) | {24: 1} |
| distinct boot_ids | 1 |

## Placement

| shape | MODAL_REGION | cloud | n |
|---|---|---|---|
| 2c-4g | ap-south | CLOUD_PROVIDER_AZURE | 4 |
| 2c-4g | eu-west | CLOUD_PROVIDER_AWS | 1 |
| 2c-4g | eu-west | CLOUD_PROVIDER_AZURE | 1 |
| 2c-4g | us-east | CLOUD_PROVIDER_AZURE | 19 |
| 2c-4g | us-east | CLOUD_PROVIDER_GCP | 1 |
| 2c-4g | us-west | CLOUD_PROVIDER_AZURE | 4 |
| 8c-32g | ap | CLOUD_PROVIDER_AZURE | 1 |
| 8c-32g | ap-south | CLOUD_PROVIDER_AZURE | 6 |
| 8c-32g | eu-west | CLOUD_PROVIDER_AWS | 1 |
| 8c-32g | eu-west | CLOUD_PROVIDER_AZURE | 4 |
| 8c-32g | eu-west | CLOUD_PROVIDER_GCP | 1 |
| 8c-32g | us-central | CLOUD_PROVIDER_GCP | 1 |
| 8c-32g | us-east | CLOUD_PROVIDER_AZURE | 67 |
| 8c-32g | us-east | CLOUD_PROVIDER_GCP | 2 |
| 8c-32g | us-west | CLOUD_PROVIDER_AZURE | 17 |

| ipinfo org | city | region | n |
|---|---|---|---|
| AS8075 Microsoft Corporation | Dulles Town Center | Virginia | 52 |
| AS8075 Microsoft Corporation | Boydton | Virginia | 34 |
| AS8075 Microsoft Corporation | Phoenix | Arizona | 21 |
| AS8075 Microsoft Corporation | Pune | Maharashtra | 10 |
| AS8075 Microsoft Corporation | Amsterdam | North Holland | 5 |
| AS396982 Google LLC | Columbus | Ohio | 3 |
| AS396982 Google LLC | Council Bluffs | Iowa | 1 |
| AS396982 Google LLC | Brussels | Brussels Capital | 1 |
| AS16509 Amazon.com, Inc. | Frankfurt am Main | Hesse | 1 |
| AS8075 Microsoft Corporation | Sydney | New South Wales | 1 |
| AS16509 Amazon.com, Inc. | Dublin | Leinster | 1 |

Distinct public IPs: **105**; distinct boot_ids: **130** (gVisor gives each sandbox its own boot_id, so this is not a host count).

| CPU | cloud | city | n |
|---|---|---|---|
| AMD EPYC 7V73X 64-Core Processor | CLOUD_PROVIDER_AZURE | Dulles Town Center | 46 |
| AMD EPYC 9V33X 96-Core Processor | CLOUD_PROVIDER_AZURE | Boydton | 34 |
| AMD EPYC 7V73X 64-Core Processor | CLOUD_PROVIDER_AZURE | Phoenix | 21 |
| AMD EPYC 7V73X 64-Core Processor | CLOUD_PROVIDER_AZURE | Pune | 10 |
| AMD EPYC 9V33X 96-Core Processor | CLOUD_PROVIDER_AZURE | Dulles Town Center | 6 |
| AMD EPYC 7V73X 64-Core Processor | CLOUD_PROVIDER_AZURE | Amsterdam | 5 |
| AMD EPYC 7B13 | CLOUD_PROVIDER_GCP | Columbus | 3 |
| AMD EPYC 7B13 | CLOUD_PROVIDER_GCP | Council Bluffs | 1 |
| AMD EPYC 7B13 | CLOUD_PROVIDER_GCP | Brussels | 1 |
| Intel(R) Xeon(R) Platinum 8375C CPU @ 2.90GHz | CLOUD_PROVIDER_AWS | Frankfurt am Main | 1 |
| AMD EPYC 9V33X 96-Core Processor | CLOUD_PROVIDER_AZURE | Sydney | 1 |
| Intel(R) Xeon(R) Platinum 8275CL CPU @ 3.00GHz | CLOUD_PROVIDER_AWS | Dublin | 1 |

## Host / memory introspection

- dmidecode -t memory: {"Can't read memory from /dev/mem": 130}
- /sys/class/dmi/id: {'ERR FileNotFoundError': 130}
- numactl --hardware: `available: 1 nodes (0)` … `['node 0 size: <not available>']`
- sandbox: dmesg starts with `[    0.000000] Starting gVisor...`; /proc/cpuinfo `model name` = `unknown`
- EDAC: `ls: cannot access '/sys/devices/system/edac/mc': No such file or directory`; vulnerabilities: `: No such file or directory`
- MemTotal seen inside the sandbox (= the whole host VM's RAM, not the container limit):
  - AMD EPYC 7B13: 326 GiB × 3
  - AMD EPYC 7B13: 790 GiB × 2
  - AMD EPYC 7V73X 64-Core Processor: 396 GiB × 82
  - AMD EPYC 9V33X 96-Core Processor: 676 GiB × 41
  - Intel(R) Xeon(R) Platinum 8275CL CPU @ 3.00GHz: 138 GiB × 1
  - Intel(R) Xeon(R) Platinum 8375C CPU @ 2.90GHz: 199 GiB × 1
- cgroup cpu.max: {'ERR FileNotFoundError': 130}

## Timing

- 2c-4g: spawn_to_result_s 24.1 (22.3–29.9), container_import_to_call_s 0.02 (0.01–0.22), in_container_s 13.15 (9.6–17.5)
- 8c-32g: spawn_to_result_s 21.2 (13.8–29.1), container_import_to_call_s 0.02 (0.01–0.2), in_container_s 13.5 (9.9–20.2)
- total in-container seconds: **1748**
- errors: none
