"""Modal CPU census: what hardware do fresh CPU containers land on?

Each container runs once (single use), collects everything it can see about the
CPU and host, runs short memory and matmul benchmarks, and exits.

Run:  modal run cpu_census.py                      # 100 x (8 cores, 32 GB) + 30 x (2 cores, 4 GB)
      modal run cpu_census.py --big 20 --small 0   # smaller run
Results: results/census-<ts>.jsonl and a printed summary.
"""
import inspect
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict

import modal

app = modal.App("cpu-census")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("gcc", "util-linux", "dmidecode", "pciutils", "numactl", "procps", "curl")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy")
)

STREAM_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <stdint.h>
int main(int argc, char** argv){
  long n = atol(argv[1]); int reps = 5;
  double *a = malloc(n*8), *b = malloc(n*8), *c = malloc(n*8);
  #pragma omp parallel for
  for(long i=0;i<n;i++){a[i]=1.0;b[i]=2.0;c[i]=0.0;}
  double best_copy=1e9,best_triad=1e9;
  for(int r=0;r<reps;r++){
    double t=omp_get_wtime();
    #pragma omp parallel for
    for(long i=0;i<n;i++) c[i]=a[i];
    t=omp_get_wtime()-t; if(t<best_copy)best_copy=t;
    t=omp_get_wtime();
    #pragma omp parallel for
    for(long i=0;i<n;i++) a[i]=b[i]+3.0*c[i];
    t=omp_get_wtime()-t; if(t<best_triad)best_triad=t;
  }
  printf("%f %f\n", 2.0*n*8/best_copy/1e9, 3.0*n*8/best_triad/1e9);
  return 0;
}
"""

LAT_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
int main(int argc, char** argv){
  long n = atol(argv[1]); long steps = 20000000;
  long *next = malloc(n*sizeof(long)); long *perm = malloc(n*sizeof(long));
  for(long i=0;i<n;i++) perm[i]=i;
  srand(42);
  for(long i=n-1;i>0;i--){ long j = ((long)rand()*RAND_MAX + rand()) % (i+1); long t=perm[i]; perm[i]=perm[j]; perm[j]=t; }
  for(long i=0;i<n;i++) next[perm[i]] = perm[(i+1)%n];
  struct timespec s,e; long p=0;
  clock_gettime(CLOCK_MONOTONIC,&s);
  for(long i=0;i<steps;i++) p = next[p];
  clock_gettime(CLOCK_MONOTONIC,&e);
  double ns = ((e.tv_sec-s.tv_sec)*1e9 + (e.tv_nsec-s.tv_nsec))/steps;
  printf("%f %ld\n", ns, p);
  return 0;
}
"""

CPUID_C = r"""
#include <stdio.h>
#include <string.h>
#include <cpuid.h>
int main(){
  unsigned a,b,c,d; char brand[49]={0};
  for(unsigned i=0;i<3;i++){ __cpuid(0x80000002+i,a,b,c,d);
    memcpy(brand+16*i,&a,4);memcpy(brand+16*i+4,&b,4);memcpy(brand+16*i+8,&c,4);memcpy(brand+16*i+12,&d,4);}
  __cpuid(1,a,b,c,d);
  unsigned fam=((a>>8)&0xf)+((a>>20)&0xff), mod=((a>>4)&0xf)|(((a>>16)&0xf)<<4), step=a&0xf;
  unsigned l7b=0,l7c=0,l7d=0,l71a=0; __cpuid_count(7,0,a,l7b,l7c,l7d); __cpuid_count(7,1,l71a,b,c,d);
  __cpuid(0,a,b,c,d); char ven[13]={0}; memcpy(ven,&b,4);memcpy(ven+4,&d,4);memcpy(ven+8,&c,4);
  printf("{\"brand\":\"%s\",\"vendor\":\"%s\",\"family\":%u,\"model\":%u,\"stepping\":%u,"
         "\"max_leaf\":%u,\"leaf7_ebx\":%u,\"leaf7_ecx\":%u,\"leaf7_edx\":%u,\"leaf7_1_eax\":%u}\n",
         brand,ven,fam,mod,step,a,l7b,l7c,l7d,l71a);
  return 0;
}
"""

FLAGS = ["avx2", "avx512f", "avx512bw", "avx512_vnni", "avx512_bf16", "avx512_fp16",
         "avx_vnni", "amx_tile", "amx_bf16", "amx_int8", "amx_fp16", "sha_ni", "vaes"]
SECRET_HINTS = ("TOKEN", "SECRET", "KEY", "PASSWORD", "AUTH")


def sh(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()[:6000]
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def read(path, limit=4000):
    try:
        with open(path) as f:
            return f.read()[:limit].strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {type(e).__name__}"


def cpu_info():
    raw = read("/proc/cpuinfo", 2_000_000)
    procs = [p for p in raw.split("\n\n") if p.strip()]
    first = {}
    for line in procs[0].splitlines() if procs else []:
        if ":" in line:
            k, v = line.split(":", 1)
            first[k.strip()] = v.strip()
    flags = set(first.get("flags", "").split())
    mhz = [float(m) for m in re.findall(r"cpu MHz\s*:\s*([\d.]+)", raw)]
    caches = {}
    for idx in range(6):
        base = f"/sys/devices/system/cpu/cpu0/cache/index{idx}"
        if os.path.exists(base):
            caches[f"L{read(base + '/level')}-{read(base + '/type')}"] = read(base + "/size")
    return {
        "model_name": first.get("model name"),
        "vendor": first.get("vendor_id"),
        "family": first.get("cpu family"), "model": first.get("model"),
        "stepping": first.get("stepping"), "microcode": first.get("microcode"),
        "cache_size_cpuinfo": first.get("cache size"),
        "siblings": first.get("siblings"), "cpu_cores_field": first.get("cpu cores"),
        "physical_ids": sorted({re.findall(r"physical id\s*:\s*(\d+)", p)[0]
                                for p in procs if re.findall(r"physical id\s*:\s*(\d+)", p)}),
        "logical_cpus_in_cpuinfo": len(procs),
        "mhz_min_max": [min(mhz), max(mhz)] if mhz else None,
        "flags_of_interest": {f: (f in flags) for f in FLAGS},
        "n_flags": len(flags),
        "hypervisor_flag": "hypervisor" in flags,
        "sys_caches": caches,
        "bugs": first.get("bugs"),
        "address_sizes": first.get("address sizes"),
        "bogomips": first.get("bogomips"),
        "all_flags": sorted(flags),
        "raw_cpuid": raw_cpuid(),
    }


def raw_cpuid():
    """Ask the CPU directly; /proc/cpuinfo under gVisor hides the model name."""
    os.makedirs("/tmp/b", exist_ok=True)
    with open("/tmp/b/cpuid.c", "w") as f:
        f.write(CPUID_C)
    r = sh("gcc -O1 /tmp/b/cpuid.c -o /tmp/b/cpuid && /tmp/b/cpuid")
    try:
        d = json.loads(r.splitlines()[-1])
        d["brand"] = d["brand"].strip()
        return d
    except Exception:  # noqa: BLE001
        return {"raw": r}


def host_info():
    env = {k: v for k, v in os.environ.items()
           if k.startswith("MODAL_") and not any(h in k for h in SECRET_HINTS)}
    dmi = {}
    for f in ["sys_vendor", "product_name", "product_version", "board_vendor", "board_name",
              "bios_vendor", "bios_version", "chassis_vendor"]:
        dmi[f] = read(f"/sys/class/dmi/id/{f}", 200)
    return {
        "os_cpu_count": os.cpu_count(),
        "affinity_cpus": len(os.sched_getaffinity(0)),
        "cgroup_cpu_max": read("/sys/fs/cgroup/cpu.max", 200),
        "cgroup_mem_max": read("/sys/fs/cgroup/memory.max", 200),
        "meminfo": read("/proc/meminfo", 1500),
        "uname": sh("uname -a"),
        "proc_version": read("/proc/version", 500),
        "lscpu": sh("lscpu"),
        "numa_nodes": sh("ls /sys/devices/system/node 2>&1 | grep node"),
        "numactl": sh("numactl --hardware"),
        "dmidecode_memory": sh("dmidecode -t memory | head -80"),
        "dmidecode_system": sh("dmidecode -t system | head -30"),
        "dmi_sysfs": dmi,
        "lspci": sh("lspci 2>&1 | head -30"),
        "dmesg_head": sh("dmesg 2>&1 | head -15"),
        "vulnerabilities": sh("grep -r . /sys/devices/system/cpu/vulnerabilities/ 2>&1 | sed 's#.*/##' | head -20"),
        "proc_cmdline": read("/proc/cmdline", 500),
        "proc_self_cgroup": read("/proc/self/cgroup", 500),
        "cgroup_files": sh("ls /sys/fs/cgroup 2>&1 | head -40"),
        "edac_mc": sh("ls /sys/devices/system/edac/mc 2>&1 | head"),
        "hugepages": sh("grep -i huge /proc/meminfo"),
        "sandbox_hint": sh("dmesg 2>&1 | grep -i -m3 -E 'gvisor|runsc'; ls /proc/self/ | grep -c . "),
        "boot_id": read("/proc/sys/kernel/random/boot_id", 100),
        "modal_env": env,
        "public_ip_info": sh("curl -s -m 5 https://ipinfo.io/json"),
    }


def bench(mem_gib, n_threads):
    out = {}
    os.makedirs("/tmp/b", exist_ok=True)
    with open("/tmp/b/stream.c", "w") as f:
        f.write(STREAM_C)
    with open("/tmp/b/lat.c", "w") as f:
        f.write(LAT_C)
    out["gcc"] = sh("gcc -O3 -march=native -fopenmp /tmp/b/stream.c -o /tmp/b/stream && "
                    "gcc -O2 /tmp/b/lat.c -o /tmp/b/lat && echo ok")
    # 3 arrays of doubles, use about 1/6 of memory, capped at 3 GB total
    n = int(min(3 * 2**30, mem_gib * 2**30 / 6) / 24)
    for label, thr in [("all", n_threads), ("1", 1)]:
        r = sh(f"OMP_NUM_THREADS={thr} OMP_PROC_BIND=spread /tmp/b/stream {n}", timeout=120)
        try:
            cp, tr = map(float, r.split())
            out[f"stream_copy_gbs_{label}"] = round(cp, 1)
            out[f"stream_triad_gbs_{label}"] = round(tr, 1)
        except Exception:  # noqa: BLE001
            out[f"stream_raw_{label}"] = r
    lat_n = int(min(512 * 2**20, mem_gib * 2**30 / 8) / 8)
    r = sh(f"/tmp/b/lat {lat_n}", timeout=120)
    try:
        out["mem_latency_ns"] = round(float(r.split()[0]), 1)
    except Exception:  # noqa: BLE001
        out["lat_raw"] = r

    try:
        out.update(torch_bench(n_threads))
    except Exception as e:  # noqa: BLE001
        out["torch_err"] = repr(e)
    return out


TORCH_BENCH_PY = r"""
import json, sys, time
import torch
n_threads = int(sys.argv[1])
torch.set_num_threads(n_threads)
out = {"torch_version": torch.__version__,
       "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
       "torch_threads": torch.get_num_threads()}
try:
    out["mkldnn_bf16_supported"] = bool(torch.ops.mkldnn._is_mkldnn_bf16_supported())
except Exception:
    out["mkldnn_bf16_supported"] = None

def emit():
    print(json.dumps(out), flush=True)

def gflops(m, k, nn, dtype, reps, budget_s=8.0):
    a = torch.randn(m, k, dtype=dtype); b = torch.randn(k, nn, dtype=dtype)
    t = time.perf_counter(); torch.matmul(a, b); first = time.perf_counter() - t
    if first * reps > budget_s:
        reps = 0
    t = time.perf_counter()
    for _ in range(reps):
        torch.matmul(a, b)
    dt = (time.perf_counter() - t) / reps if reps else first
    return round(2 * m * k * nn / dt / 1e9, 1)

# probe bf16 on a small matmul first: some CPUs (no avx512_bf16) hit a very slow fallback
out["gflops_bf16_probe_512"] = gflops(512, 512, 512, torch.bfloat16, 3); emit()
out["gflops_fp32_2048"] = gflops(2048, 2048, 2048, torch.float32, 5); emit()
enc32 = gflops(320, 4096, 12288, torch.float32, 5)
out["gflops_fp32_encoder_shape"] = enc32; emit()
FL = 2 * 6.95e9 * 320  # Qwen3-VL 8B text part, ~6.95e9 non-embedding params, 320-token prompt
out["est_encoder_s_320tok_fp32"] = round(FL / (enc32 * 1e9), 2) if enc32 else None
if out["gflops_bf16_probe_512"] >= 20:
    out["gflops_bf16_2048"] = gflops(2048, 2048, 2048, torch.bfloat16, 5); emit()
    enc = gflops(320, 4096, 12288, torch.bfloat16, 5)
    out["gflops_bf16_encoder_shape"] = enc
    out["est_encoder_s_320tok_bf16"] = round(FL / (enc * 1e9), 2) if enc else None
else:
    out["bf16_skipped_slow_fallback"] = True
    out["est_encoder_s_320tok_bf16"] = round(FL / (out["gflops_bf16_probe_512"] * 1e9), 1)
emit()
"""


def torch_bench(n_threads):
    with open("/tmp/b/tb.py", "w") as f:
        f.write(TORCH_BENCH_PY)
    try:
        r = subprocess.run([sys.executable, "/tmp/b/tb.py", str(n_threads)],
                           capture_output=True, text=True, timeout=90)
        lines, err, timed_out = r.stdout.strip().splitlines(), r.stderr[-500:], False
    except subprocess.TimeoutExpired as e:
        so = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        lines, err, timed_out = so.strip().splitlines(), "timeout", True
    out = json.loads(lines[-1]) if lines else {}
    if timed_out:
        out["torch_timeout"] = True
    if not lines:
        out["torch_err"] = err
    return out


IMPORT_T = time.time()


def _single_use_kwargs():
    params = inspect.signature(app.function).parameters
    if "single_use_containers" in params:
        return {"single_use_containers": True}
    return {"max_inputs": 1}


def run_census(shape, cpu, mem_gib):
    call_t = time.time()
    t0 = time.perf_counter()
    rec = {"shape": shape, "requested_cpu": cpu, "requested_mem_gib": mem_gib,
           "container_import_to_call_s": round(call_t - IMPORT_T, 2), "ts": call_t}
    try:
        rec["cpu"] = cpu_info()
    except Exception as e:  # noqa: BLE001
        rec["cpu_err"] = repr(e)
    try:
        rec["host"] = host_info()
    except Exception as e:  # noqa: BLE001
        rec["host_err"] = repr(e)
    try:
        rec["bench"] = bench(mem_gib, max(1, int(round(cpu * 2))))
    except Exception as e:  # noqa: BLE001
        rec["bench_err"] = repr(e)
    rec["in_container_s"] = round(time.perf_counter() - t0, 1)
    print(f"done {shape} in {rec['in_container_s']}s", flush=True)
    return rec


@app.function(image=image, cpu=8.0, memory=32768, timeout=240, scaledown_window=2,
              **_single_use_kwargs())
def census_big(i: int):
    return run_census("8c-32g", 8.0, 32)


@app.function(image=image, cpu=2.0, memory=4096, timeout=240, scaledown_window=2,
              **_single_use_kwargs())
def census_small(i: int):
    return run_census("2c-4g", 2.0, 4)


def summarize(recs):
    print(f"\n=== {len(recs)} containers ===")
    by_cpu = defaultdict(list)
    for r in recs:
        c = r.get("cpu", {})
        key = (r["shape"], c.get("raw_cpuid", {}).get("brand") or c.get("model_name") or "?")
        by_cpu[key].append(r)
    for (shape, model), rs in sorted(by_cpu.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        fl = rs[0].get("cpu", {}).get("flags_of_interest", {})
        tags = [f for f in ("avx512f", "avx512_bf16", "amx_bf16") if fl.get(f)]

        def med(k):
            vals = [r.get("bench", {}).get(k) for r in rs]
            vals = [v for v in vals if isinstance(v, (int, float))]
            return round(statistics.median(vals), 1) if vals else None
        regions = Counter(r.get("host", {}).get("modal_env", {}).get("MODAL_REGION", "?") for r in rs)
        clouds = Counter(r.get("host", {}).get("modal_env", {}).get("MODAL_CLOUD_PROVIDER", "?") for r in rs)
        print(f"[{shape}] {len(rs):3d}x {model}  flags={','.join(tags) or 'avx2-only'}")
        print(f"      triad {med('stream_triad_gbs_all')} GB/s (1 thread {med('stream_triad_gbs_1')}), "
              f"latency {med('mem_latency_ns')} ns, bf16 enc-shape {med('gflops_bf16_encoder_shape')} GFLOPS, "
              f"est encoder {med('est_encoder_s_320tok_bf16')} s, torch={rs[0].get('bench', {}).get('torch_cpu_capability')}")
        print(f"      regions {dict(regions)} clouds {dict(clouds)}")


@app.local_entrypoint()
def main(big: int = 100, small: int = 30, waves: int = 5, gap_s: int = 45):
    os.makedirs("results", exist_ok=True)
    path = f"results/census-{int(time.time())}.jsonl"
    recs = []
    start = time.time()
    for w in range(waves):
        nb = big // waves + (1 if w < big % waves else 0)
        ns = small // waves + (1 if w < small % waves else 0)
        t = time.time()
        calls = [census_big.spawn(i) for i in range(nb)] + [census_small.spawn(i) for i in range(ns)]
        for c in calls:
            try:
                r = c.get(timeout=900)
                r["spawn_to_result_s"] = round(time.time() - t, 1)
                recs.append(r)
                with open(path, "a") as f:
                    f.write(json.dumps(r) + "\n")
            except Exception as e:  # noqa: BLE001
                print("call failed:", repr(e))
        print(f"wave {w + 1}/{waves}: {len(calls)} containers done in {time.time() - t:.0f}s")
        if w < waves - 1:
            time.sleep(gap_s)
    secs = sum(r.get("in_container_s", 0) for r in recs)
    print(f"\nwrote {path}; total in-container time {secs:.0f}s, wall {time.time() - start:.0f}s")
    summarize(recs)
