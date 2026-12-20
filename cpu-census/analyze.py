"""Turn census JSONL into RESULTS.md-ready markdown.  python3 analyze.py results/census-*.jsonl"""
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict

# public spec knowledge per CPU (not measured: gVisor hides DMI/SPD)
KNOWN = {
    "AMD EPYC 9V33X": "Zen 4 Genoa-X (Azure HBv4/HX-series part, 3D V-Cache), DDR5-4800, 12 ch/socket",
    "AMD EPYC 7V73X": "Zen 3 Milan-X (Azure HBv3-class, 3D V-Cache), DDR4-3200, 8 ch/socket",
    "AMD EPYC 7763": "Zen 3 Milan, DDR4-3200, 8 ch/socket",
    "AMD EPYC 9R14": "Zen 4 Genoa (AWS), DDR5-4800, 12 ch/socket",
    "AMD EPYC 7R13": "Zen 3 Milan (AWS), DDR4-3200, 8 ch/socket",
    "AMD EPYC 7B13": "Zen 3 Milan (GCP), DDR4-3200",
    "AMD EPYC 9B14": "Zen 4 Genoa (GCP), DDR5-4800",
}


def brand(r):
    c = r.get("cpu", {})
    return (c.get("raw_cpuid", {}).get("brand") or c.get("model_name") or "?").strip()


def stats(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return "–"
    return f"{st.median(vals):g} ({min(vals):g}–{max(vals):g})"


def main(paths):
    recs = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    out = []
    w = out.append
    w(f"Containers: **{len(recs)}** ({Counter(r['shape'] for r in recs)})\n")

    w("## CPU models per shape\n")
    w("| shape | CPU (raw CPUID brand) | fam/model | count | avx512f | avx512_bf16 | amx_bf16 | torch capability |")
    w("|---|---|---|---|---|---|---|---|")
    groups = defaultdict(list)
    for r in recs:
        groups[(r["shape"], brand(r))].append(r)
    for (shape, b), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        c = rs[0]["cpu"]
        fl = c["flags_of_interest"]
        caps = Counter(x.get("bench", {}).get("torch_cpu_capability") for x in rs)
        w(f"| {shape} | {b} | {c['family']}/{c['model']} | {len(rs)} | {fl['avx512f']} | {fl['avx512_bf16']} | "
          f"{fl['amx_bf16']} | {dict(caps)} |")

    w("\n## Benchmarks per CPU model (median, min–max)\n")
    keys = [("stream_triad_gbs_all", "triad all-thr GB/s"), ("stream_triad_gbs_1", "triad 1-thr GB/s"),
            ("mem_latency_ns", "latency ns"), ("gflops_fp32_2048", "fp32 2048 GF"),
            ("gflops_bf16_2048", "bf16 2048 GF"), ("gflops_fp32_encoder_shape", "fp32 enc GF"),
            ("gflops_bf16_encoder_shape", "bf16 enc GF"), ("gflops_bf16_probe_512", "bf16 512 probe GF"),
            ("est_encoder_s_320tok_bf16", "est enc s bf16"), ("est_encoder_s_320tok_fp32", "est enc s fp32")]
    for (shape, b), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        w(f"**[{shape}] {b}** — n={len(rs)}, {KNOWN.get(b.replace(' 96-Core Processor','').replace(' 64-Core Processor',''), '')}\n")
        w("| metric | value |\n|---|---|")
        for k, lab in keys:
            w(f"| {lab} | {stats([x.get('bench', {}).get(k) for x in rs])} |")
        c = rs[0]["cpu"]
        w(f"| L-caches (sysfs) | {c.get('sys_caches')} |")
        w(f"| cpuinfo cache size | {c.get('cache_size_cpuinfo')} |")
        w(f"| MHz reported | {stats([x['cpu']['mhz_min_max'][1] for x in rs if x['cpu'].get('mhz_min_max')])} |")
        w(f"| visible CPUs (os.cpu_count) | {dict(Counter(x['host']['os_cpu_count'] for x in rs))} |")
        w(f"| distinct boot_ids | {len({x['host']['boot_id'] for x in rs})} |")
        w("")

    w("## Placement\n")
    reg = Counter((r["shape"], r["host"]["modal_env"].get("MODAL_REGION"), r["host"]["modal_env"].get("MODAL_CLOUD_PROVIDER")) for r in recs)
    w("| shape | MODAL_REGION | cloud | n |\n|---|---|---|---|")
    for (s, a, b), n in sorted(reg.items()):
        w(f"| {s} | {a} | {b} | {n} |")
    loc = Counter()
    ips = set()
    for r in recs:
        try:
            j = json.loads(r["host"]["public_ip_info"])
            loc[(j.get("org"), j.get("city"), j.get("region"))] += 1
            ips.add(j.get("ip"))
        except Exception:  # noqa: BLE001
            loc[("?", "?", "?")] += 1
    w("\n| ipinfo org | city | region | n |\n|---|---|---|---|")
    for (o, c, rg), n in loc.most_common():
        w(f"| {o} | {c} | {rg} | {n} |")
    w(f"\nDistinct public IPs: **{len(ips)}**; distinct boot_ids: **{len({r['host']['boot_id'] for r in recs})}** "
      f"(gVisor gives each sandbox its own boot_id, so this is not a host count).")
    pm = Counter((brand(r), r["host"]["modal_env"].get("MODAL_CLOUD_PROVIDER"),
                  json.loads(r["host"]["public_ip_info"]).get("city") if r["host"]["public_ip_info"].startswith("{") else "?")
                 for r in recs)
    w("\n| CPU | cloud | city | n |\n|---|---|---|---|")
    for (b, cl, ci), n in pm.most_common():
        w(f"| {b} | {cl} | {ci} | {n} |")

    w("\n## Host / memory introspection\n")
    r0 = recs[0]["host"]
    dm = Counter(r["host"]["dmidecode_memory"].splitlines()[-1][:80] for r in recs)
    w(f"- dmidecode -t memory: {dict(dm)}")
    w(f"- /sys/class/dmi/id: {dict(Counter(str(r['host']['dmi_sysfs']['sys_vendor']) for r in recs))}")
    w(f"- numactl --hardware: `{r0['numactl'].splitlines()[0]}` … `{[l for l in r0['numactl'].splitlines() if 'size' in l]}`")
    w(f"- sandbox: dmesg starts with `{r0['dmesg_head'].splitlines()[0]}`; /proc/cpuinfo `model name` = `{recs[0]['cpu']['model_name']}`")
    w(f"- EDAC: `{r0['edac_mc'][:80]}`; vulnerabilities: `{r0['vulnerabilities'][:80]}`")
    memtot = Counter(re.search(r"MemTotal:\s*(\d+)", r["host"]["meminfo"]).group(1) for r in recs if "MemTotal" in r["host"]["meminfo"])
    mt = Counter((brand(r), round(int(re.search(r"MemTotal:\s*(\d+)", r["host"]["meminfo"]).group(1)) / 2**20))
                 for r in recs if "MemTotal" in r["host"]["meminfo"])
    w("- MemTotal seen inside the sandbox (= the whole host VM's RAM, not the container limit):")
    for (b, gib), n in sorted(mt.items()):
        w(f"  - {b}: {gib} GiB × {n}")
    w(f"- cgroup cpu.max: {dict(Counter(r['host']['cgroup_cpu_max'][:40] for r in recs))}")

    w("\n## Timing\n")
    for shape in sorted({r["shape"] for r in recs}):
        rs = [r for r in recs if r["shape"] == shape]
        w(f"- {shape}: spawn_to_result_s {stats([r.get('spawn_to_result_s') for r in rs])}, "
          f"container_import_to_call_s {stats([r.get('container_import_to_call_s') for r in rs])}, "
          f"in_container_s {stats([r.get('in_container_s') for r in rs])}")
    w(f"- total in-container seconds: **{sum(r.get('in_container_s', 0) for r in recs):.0f}**")
    errs = Counter(k for r in recs for k in ("cpu_err", "host_err", "bench_err") if k in r)
    errs.update(k for r in recs for k in ("torch_timeout", "torch_err") if k in r.get("bench", {}))
    w(f"- errors: {dict(errs) or 'none'}")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
