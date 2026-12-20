"""Build the tester site's compare section from results/ in this repo.

  python site/build_compare.py OUT_DIR

Writes OUT_DIR/index.html (hub: headline + every stage), one page per stage with results
(OUT_DIR/stage-N/), copies the images next to each page, and keeps old URLs working
(OUT_DIR/lossless/ forwards to stage-7, old root image names stay in OUT_DIR).
Pages are generated so the source stays free of literal HTML tags. No secrets are read.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import request_charts  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REPORT_URL = "https://claude.ai/artifact/JWf7jpZGDf968LvwJ6azbY"
REPO_URL = "https://github.com/ohommos/ideogram-optimisations"
PROMPT = "make the jacket bright red, keep everything else the same"
PHOTO = ("CC0 photo from Wikimedia Commons: \"Fashion Time, Modeling Photography in Tbilisi - "
         "Iranian Model - Jorj Barber 24\" by Mostafameraji, scaled to 1365x2048. Output 1344x2048, seed 7, H100 80GB.")
esc = html.escape
LT = "\x3c"


def el(tag: str, inner: str = "", **attrs) -> str:
  attr = "".join(f' {k.rstrip("_")}="{esc(str(v))}"' for k, v in attrs.items())
  return LT + tag + attr + ">" + inner + LT + "/" + tag + ">"


def img(src: str) -> str:
  return LT + f'img src="{esc(src)}" loading="lazy" alt="{esc(src)}">'


def link(text: str, href: str) -> str:
  return el("a", esc(text), href=href)


CSS = ("body{font-family:system-ui,sans-serif;margin:24px auto;max-width:1400px;padding:0 16px;color:#1a1a1a;background:#fff}"
       "@media (prefers-color-scheme:dark){body{background:#151515;color:#e8e8e8} a{color:#8ab4ff} td,th{border-color:#444!important}}"
       ".g{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px} figure{margin:0}"
       "figure img,.wide img{width:100%;border:1px solid #8884;border-radius:6px} figcaption{font-size:13px;margin-top:4px}"
       "table{border-collapse:collapse;margin:8px 0 20px;display:block;overflow-x:auto} td,th{border:1px solid #ddd;padding:4px 8px;font-size:13px;vertical-align:top}"
       ".big{font-size:20px;line-height:1.5} .note{font-size:13px;opacity:.8} nav{margin-bottom:16px;font-size:14px}")


def page(title: str, body: str, back: bool = True) -> str:
  nav = el("nav", link("← all stages", "../") + " · " + link("main report", REPORT_URL) + " · " + link("repo", REPO_URL)) if back else ""
  return ("\x3c!doctype html>\x3cmeta charset=\"utf-8\">\x3cmeta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
          + el("title", esc(title)) + el("style", CSS) + nav + el("h1", esc(title)) + body)


def table(head: list[str], rows: list[list]) -> str:
  h = el("tr", "".join(el("th", esc(x)) for x in head))
  return el("table", h + "".join(el("tr", "".join(el("td", esc("" if c is None else str(c))) for c in r)) for r in rows))


def cards(items: list[tuple[str, str]]) -> str:
  return el("div", "".join(el("figure", img(f) + el("figcaption", esc(c))) for f, c in items), class_="g")


def load(stage: str, name: str = "summary.json") -> dict:
  return json.loads((RESULTS / stage / name).read_text())


def copy_images(stage: str, out: Path, names: list[str]) -> None:
  out.mkdir(parents=True, exist_ok=True)
  for n in names:
    src = RESULTS / stage / n
    if src.exists():
      shutil.copy2(src, out / n)


def secs(s: dict, k: str):
  v = s.get(k)
  return v.get("inference_seconds") if isinstance(v, dict) else None


def phases(v: dict) -> str:
  p = v.get("phase_seconds") or {}
  return ", ".join(f"{k} {p[k]}" for k in ("encode_text", "denoise_and_other", "decode", "snapback") if k in p)


def stage_rows(s: dict, keys: list[str]) -> list[list]:
  rows = []
  for k in keys:
    v = s.get(k)
    if isinstance(v, dict) and "inference_seconds" in v:
      rows.append([k, v.get("steps"), v["inference_seconds"], phases(v), v.get("peak_gpu_memory_gb")])
  return rows



def verdict(name: str, d: dict) -> str:
  """PASS = identical, or rounding (mean <= 0.25/255). Comparing outputs with a different step
  count, or with vs without TurboTime, is a deliberate quality trade, not pass/fail."""
  a, _, b = name.partition("_vs_")
  steps = lambda k: (re.search(r"_(\d+)(?:_rerun)?$", k) or [None, None])[1]
  turbo = lambda k: "turbo" in k or k.startswith("whole_")  # stage-6 whole_* runs had TurboTime merged
  if b and (steps(a) != steps(b) or turbo(a) != turbo(b)):
    return f"quality trade (TurboTime / fewer steps, not pass/fail): mean {d['mean']}, max {d['max']}"
  if d.get("identical"):
    return "PASS: identical"
  if d.get("mean", 99) <= 0.25:
    return f"PASS: rounding only (mean {d['mean']}/255, max {d['max']})"
  return f"FAIL: mean {d['mean']}, max {d['max']}"


def checks(diffs: dict) -> str:
  rows = [[name.replace("_vs_", "  vs  "), verdict(name, d)] for name, d in diffs.items()]
  return el("h2", "Output check vs previous stage (pixel diff, same photo, seed and prompt)") + table(["compared", "result"], rows)


def pair(prev: tuple[str, str], this: tuple[str, str]) -> str:
  return el("h2", "Side by side with the previous stage") + cards([prev, this])


# --------------------------------------------------------------------------------------------
def build_stage5(out: Path) -> None:
  s = load("stage-5")
  imgs = ["input.jpg", "original_12.jpg", "optimized_12.jpg", "original_4.jpg", "maskfree_sdpa_4.jpg",
          "maskfree_best_4.jpg", "compiled_4.jpg", "turbo_4.jpg"]
  copy_images("stage-5", out, imgs)
  cold = ""
  for f in ("coldstart-v4-round1.txt", "coldstart-v4-round2.txt"):
    p = RESULTS / "stage-5" / f
    if p.exists():
      cold += el("h3", esc(f)) + el("pre", esc(p.read_text()))
  body = (el("p", el("b", "Prompt: ") + esc(PROMPT)) + el("p", esc(PHOTO), class_="note")
          + el("p", "Mask-free attention and per-block torch.compile, deployed as h100-bf16-opt. 12-step 2K edit 13.38 s → 8.02 s; "
                    "uncompiled 4-step stages are byte-identical to the original.")
          + cards([("input.jpg", "input"), ("original_12.jpg", f"original, 12 steps: {secs(s, 'original_12')} s"),
                   ("optimized_12.jpg", f"optimised, 12 steps: {secs(s, 'optimized_12')} s"),
                   ("turbo_4.jpg", f"+ TurboTime, 4 steps: {secs(s, 'turbo_4')} s")])
          + pair(("original_12.jpg", "previous: stock code, 12 steps"), ("optimized_12.jpg", "this stage: optimised, 12 steps"))
          + checks(load("stage-5", "pixel_diffs.json"))
          + el("h2", "Timings") + table(["stage", "steps", "seconds", "phases (s)", "peak GPU GB"],
                                        stage_rows(s, ["original_4", "maskfree_sdpa_4", "maskfree_best_4", "compiled_4", "original_12", "optimized_12", "turbo_4"]))
          + el("h2", "Attention kernel benchmark (2K sequence)") + el("pre", esc(json.dumps(s.get("attention_benchmark"), indent=2)))
          + el("h2", "Cold starts of the deployed bf16-opt (2048x2048, 12 steps)") + cold)
  body += el("h2", "Request time breakdown (warm, generation phases)") + request_charts.section(
    request_charts.stage_rows("stage-5", ["original_4", "maskfree_sdpa_4", "maskfree_best_4", "compiled_4", "original_12", "optimized_12", "turbo_4"]))
  (out / "index.html").write_text(page("Stage 5: optimised bf16", body))


def build_stage6(out: Path) -> None:
  s = load("stage-6")
  imgs = ["input.jpg", "turbo_8.jpg", "turbo_4.jpg", "turbo_4_rerun.jpg", "whole_default_4.jpg", "whole_default_8.jpg",
          "whole_reduce_overhead_4.jpg", "whole_reduce_overhead_8.jpg", "side-by-side.jpg", "detail-crops.jpg", "optimized_12.jpg"]
  copy_images("stage-6", out, imgs)
  copy_images("stage-5", out, ["turbo_4.jpg", "optimized_12.jpg"])
  rows = stage_rows(s, ["optimized_12", "turbo_4", "turbo_4_rerun", "turbo_8", "whole_default_4", "whole_default_8",
                        "whole_reduce_overhead_4", "whole_reduce_overhead_8"])
  extra = {k: s[k] for k in s if k.endswith("compile_and_warmup_seconds")}
  body = (el("p", el("b", "Prompt: ") + esc(PROMPT)) + el("p", esc(PHOTO), class_="note")
          + el("p", "TurboTime LoRA (non-commercial licence) at 4 and 8 steps; whole-model compile with and without CUDA graphs "
                    "gave no gain over per-block compile (same speed, rounding-only pixel differences, CUDA graphs pixel-identical).")
          + cards([("input.jpg", "input"), ("optimized_12.jpg", f"optimised 12 steps: {secs(s, 'optimized_12')} s"),
                   ("turbo_8.jpg", f"Turbo 8 steps: {secs(s, 'turbo_8')} s"), ("turbo_4.jpg", f"Turbo 4 steps: {secs(s, 'turbo_4')} s"),
                   ("whole_reduce_overhead_8.jpg", f"Turbo 8, whole model + CUDA graphs: {secs(s, 'whole_reduce_overhead_8')} s")])
          + pair(("turbo_8.jpg", "previous: Turbo 8, per-block compile"), ("whole_reduce_overhead_8.jpg", "this stage: Turbo 8, whole model + CUDA graphs"))
          + checks(load("stage-6", "pixel_diffs.json"))
          + el("h2", "Detail crops (input / optimised 12 / Turbo 8 / Turbo 4)") + el("div", img("detail-crops.jpg"), class_="wide")
          + el("h2", "Timings") + table(["stage", "steps", "seconds", "phases (s)", "peak GPU GB"], rows)
          + el("pre", esc(json.dumps(extra, indent=2))))
  (out / "index.html").write_text(page("Stage 6: TurboTime and whole-model compile", body))


def build_stage7(out: Path) -> None:
  s = load("stage-7")
  keys = ["base_12", "cache_12", "skiplast_12", "cache_skiplast_12", "fa3_12", "all_12", "base_turbo_4", "all_turbo_4",
          "base_turbo_8", "all_turbo_8"]
  copy_images("stage-7", out, [f"{k}.jpg" for k in keys])
  copy_images("stage-5", out, ["input.jpg"])
  rows = []
  for k in keys:
    v = s.get(k)
    if not isinstance(v, dict):
      continue
    c = v.get("config", {})
    sp = next((x for n, x in s.get("speed_vs_base", {}).items() if n.startswith(k + "_vs")), None)
    px = next((x for n, x in s.get("pixel_diffs", {}).items() if n.startswith(k + "_vs")), None)
    rows.append([k, v["steps"], c.get("cache"), c.get("skip_last"), c.get("attention"), v["inference_seconds"], v.get("rep_seconds"),
                 f"-{sp['percent']}%" if sp else "base",
                 ("identical" if px["identical"] else f"mean {px['mean']}, max {px['max']}") if px else "-", v["peak_gpu_memory_gb"]])
  body = (el("p", el("b", "Prompt: ") + esc(PROMPT)) + el("p", esc(PHOTO), class_="note")
          + el("p", "Text/reference projections cached per request, last block skipped for unused tokens, FlashAttention 3. "
                    "Combined: 12 steps 7.99 → 7.62 s, Turbo 4 3.57 → 3.41 s, Turbo 8 5.81 → 5.52 s.")
          + cards([("input.jpg", "input"), ("base_12.jpg", f"base 12: {secs(s, 'base_12')} s"), ("all_12.jpg", f"all tricks 12: {secs(s, 'all_12')} s"),
                   ("base_turbo_8.jpg", f"base Turbo 8: {secs(s, 'base_turbo_8')} s"), ("all_turbo_8.jpg", f"all Turbo 8: {secs(s, 'all_turbo_8')} s")])
          + pair(("base_12.jpg", "previous stage (stage 6 setup), 12 steps"), ("all_12.jpg", "this stage: all tricks, 12 steps"))
          + checks(s.get("pixel_diffs", {}))
          + el("h2", "Timings") + table(["stage", "steps", "cache", "skip last", "attention", "best s", "runs", "vs base", "pixels vs base", "peak GB"], rows))
  body += el("h2", "Request time breakdown (warm, generation phases)") + request_charts.section(
    request_charts.stage_rows("stage-7", [k for k, v in load("stage-7").items() if isinstance(v, dict) and v.get("phase_seconds")]))
  (out / "index.html").write_text(page("Stage 7: FlashAttention 3 and small lossless wins", body))


def build_stage9(out: Path) -> None:
  s = load("stage-9")
  keys = ["base_12", "trim_12", "snap_12", "both_12", "base_turbo_8", "trim_turbo_8", "snap_turbo_8", "both_turbo_8"]
  copy_images("stage-9", out, [f"{k}.jpg" for k in keys])
  copy_images("stage-5", out, ["input.jpg"])
  rows = []
  for k in keys:
    v = s.get(k)
    if not isinstance(v, dict):
      continue
    sp = next((x for n, x in s.get("speed_vs_base", {}).items() if n.startswith(k + "_vs")), None)
    px = next((x for n, x in s.get("pixel_diffs", {}).items() if n.startswith(k + "_vs")), None)
    rows.append([k, v["steps"], v["inference_seconds"], phases(v), f"-{sp['percent']}%" if sp else "base",
                 ("identical" if px["identical"] else f"mean {px['mean']}, max {px['max']}") if px else "-", v.get("peak_gpu_memory_gb")])
  body = (el("p", el("b", "Prompt: ") + esc(PROMPT)) + el("p", esc(PHOTO), class_="note")
          + el("p", "On top of stage 7 (FA3 + cache + skip): the text encoder runs on the text tokens only (trim), and snapback "
                    "only on the edited area (snap). 12 steps 7.64 → 6.88 s, Turbo 8 5.54 → 4.78 s. Trim: rounding only; snap: pixel-identical.")
          + cards([("input.jpg", "input"), ("base_12.jpg", f"base 12: {secs(s, 'base_12')} s"), ("both_12.jpg", f"trim + snap 12: {secs(s, 'both_12')} s"),
                   ("base_turbo_8.jpg", f"base Turbo 8: {secs(s, 'base_turbo_8')} s"), ("both_turbo_8.jpg", f"trim + snap Turbo 8: {secs(s, 'both_turbo_8')} s")])
          + pair(("base_12.jpg", "previous stage (stage 7 setup), 12 steps"), ("both_12.jpg", "this stage: trim + snap, 12 steps"))
          + checks(s.get("pixel_diffs", {}))
          + el("h2", "Timings") + table(["stage", "steps", "seconds", "phases (s)", "vs base", "pixels vs base", "peak GB"], rows)
          + el("p", esc(f"attention: {s.get('attention')}, warm-up {s.get('warmup_seconds')} s, torch {s.get('torch')}"), class_="note"))
  body += el("h2", "Request time breakdown (warm, generation phases)") + request_charts.section(
    request_charts.stage_rows("stage-9", [k for k, v in load("stage-9").items() if isinstance(v, dict) and v.get("phase_seconds")]))
  (out / "index.html").write_text(page("Stage 9: text-encoder trim and fast snapback", body))


def build_stage11(out: Path) -> None:
  s = load("stage-11")
  keys = ["base_12", "rows_12", "fuse_12", "vae_12", "all_12", "base_turbo_8", "all_turbo_8", "autotune_turbo_8"]
  diffs = ["diff_rows_12.png", "diff_fuse_12.png", "diff_vae_12.png", "diff_all_12.png", "diff_all_turbo_8.png", "diff_autotune_turbo_8.png"]
  copy_images("stage-11", out, [f"{k}.jpg" for k in keys] + diffs + ["input.jpg"])
  rows = []
  for k in keys:
    v = s.get(k)
    if not isinstance(v, dict):
      continue
    c = v.get("config", {})
    sp = next((x for n, x in s.get("speed_vs_base", {}).items() if n.startswith(k + "_vs")), None)
    rows.append([k, v["steps"], c.get("rows"), c.get("fuse"), c.get("vae"), v["inference_seconds"], phases(v),
                 (f"{-sp['percent']:+}%" if sp else "base"), v.get("peak_gpu_memory_gb")])
  png = s.get("png_test", {})
  body = (el("p", el("b", "Prompt: ") + esc(PROMPT)) + el("p", esc(PHOTO), class_="note")
          + el("p", "Four more lossless options on top of stage 9: text projection on text rows only (rows), fused MLP input matmul (fuse), "
                    "compiled channels-last VAE decoder (vae), and max-autotune compile. None gave a measurable gain (all within about 3%, "
                    "fused MLP 0.19 s slower), so none was adopted. VAE compile cuts decode 0.19 to 0.14 s but is lost in the noise.")
          + el("p", "Side finding: output encoding matters more. PNG (level 6) " + esc(str(png.get("png_level_6"))) + " s, PNG level 1 "
                    + esc(str(png.get("png_level_1"))) + " s, JPEG " + esc(str(png.get("jpeg_92"))) + " s per image: return JPEG.")
          + cards([("input.jpg", "input"), ("base_12.jpg", f"stage 9 base, 12 steps: {secs(s, 'base_12')} s"),
                   ("all_12.jpg", f"all four options, 12 steps: {secs(s, 'all_12')} s"),
                   ("autotune_turbo_8.jpg", f"Turbo 8 + max-autotune: {secs(s, 'autotune_turbo_8')} s")])
          + pair(("base_12.jpg", "previous: stage 9 setup, 12 steps"), ("all_12.jpg", "this stage: all four options, 12 steps"))
          + checks(s.get("pixel_diffs", {}))
          + el("h2", "Difference maps vs stage 9 base (x10 amplified)")
          + cards([(d, d.removeprefix("diff_").removesuffix(".png")) for d in diffs])
          + el("h2", "Timings") + table(["stage", "steps", "rows", "fuse", "vae", "seconds", "phases (s)", "vs base", "peak GB"], rows)
          + el("p", esc(f"attention: {s.get('attention')}; max-autotune compile {s.get('autotune_compile_seconds')} s; torch {s.get('torch')}"), class_="note"))
  body += el("h2", "Request time breakdown (warm, generation phases)") + request_charts.section(
    request_charts.stage_rows("stage-11", [k for k, v in load("stage-11").items() if isinstance(v, dict) and v.get("phase_seconds")]))
  (out / "index.html").write_text(page("Stage 11: four more lossless options (no gain, not adopted)", body))


def md_to_html(md: str) -> str:
  """Small Markdown subset: headings, tables, bullet lists, paragraphs, inline links/bold/code."""
  refs = dict(re.findall(r"^\[([^\]]+)\]:\s*(\S+)", md, flags=re.M))
  md = re.sub(r"^\[[^\]]+\]:\s*\S+\s*$", "", md, flags=re.M)

  def inline(t: str) -> str:
    t = esc(t)
    t = re.sub(r"\*\*(.+?)\*\*", lambda m: el("b", m.group(1)), t)
    t = re.sub(r"`([^`]+)`", lambda m: el("code", m.group(1)), t)
    t = re.sub(r"\[([^\]]+)\]\[([^\]]+)\]", lambda m: el("a", m.group(1), href=html.unescape(refs.get(m.group(2), "#"))), t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: el("a", m.group(1), href=html.unescape(m.group(2))), t)
    return t

  out, para, items, rows = [], [], [], []

  def flush():
    if para:
      out.append(el("p", inline(" ".join(para)))); para.clear()
    if items:
      out.append(el("ul", "".join(el("li", inline(i)) for i in items))); items.clear()
    if rows:
      cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not re.match(r"^\|[\s:|-]+\|$", r.strip())]
      if cells:
        head = el("tr", "".join(el("th", inline(c)) for c in cells[0]))
        out.append(el("table", head + "".join(el("tr", "".join(el("td", inline(c)) for c in r)) for r in cells[1:])))
      rows.clear()

  for line in md.splitlines():
    if line.startswith("#"):
      flush(); level = min(len(line) - len(line.lstrip("#")) + 1, 4); out.append(el(f"h{level}", inline(line.lstrip("#").strip())))
    elif line.strip().startswith("|"):
      if para or items: flush()
      rows.append(line)
    elif re.match(r"^\s*[-*] ", line):
      if para or rows: flush()
      items.append(re.sub(r"^\s*[-*] ", "", line))
    elif line.startswith("  ") and items:
      items[-1] += " " + line.strip()
    elif not line.strip():
      flush()
    else:
      if rows: flush()
      if items: flush()
      para.append(line.strip())
  flush()
  return "".join(out)


def build_stage10(out: Path) -> None:
  out.mkdir(parents=True, exist_ok=True)
  summary = load("stage-10", "summary-lab.json")
  bench = load("stage-10", "bench-lab.json")
  rows = [[b.get("kind"), b.get("end_to_end"), b.get("until_container_ready"), b.get("inference"), b.get("from_snapshot"),
           b.get("helpers_at_ready"), b.get("image_sha256")] for b in bench]
  report = (bench[0].get("build_report") or {}) if bench else {}
  mem = {k: report[k] for k in report if k.startswith("memory_")}
  for v in mem.values():
    if isinstance(v, dict):
      v.pop("helpers", None)
  doc = (ROOT / "docs" / "snapshot-restores.md").read_text()
  body = (el("p", "Close the torch.compile helper processes before the GPU snapshot is taken, so the snapshot is a little smaller. "
                  "18 helpers closed, host memory 6.92 → 6.42 GB (about 1% of a ~42 GB snapshot). Restores 21.7 s and 7.3 s vs 24.1 s before: "
                  "within normal variation. Output identical (same image hash on every call). Harmless, not a real speed-up.")
          + el("p", "This stage is a text-to-image restore test (2048x2048, 12 steps), so there is no input photo; outputs are compared by image hash.", class_="note")
          + el("h2", "Output check") + el("p", "PASS: identical (same image hash on every call: " + esc(", ".join(summary.get("image_hashes", []))) + ")")
          + el("h2", "Calls") + table(["kind", "end to end s", "until ready s", "inference s", "from snapshot", "helpers at ready", "image hash"], rows)
          + el("h2", "Summary") + el("pre", esc(json.dumps(summary, indent=2)))
          + el("h2", "Memory before/after closing helpers") + el("pre", esc(json.dumps(mem, indent=2)))
          + el("h2", "Notes: snapshot restores on Modal (docs/snapshot-restores.md)") + md_to_html(doc))
  (out / "index.html").write_text(page("Stage 10: close compile helpers before the snapshot", body))


def stage_table() -> list[list[str]]:
  rows = []
  readme = (ROOT / "README.md").read_text()
  section = readme.split("## Stages", 1)[1].split("\n## ", 1)[0]
  for line in section.splitlines():
    if line.startswith("| stage-"):
      cells = [c.strip() for c in line.strip().strip("|").split("|")]
      rows.append(cells[:3])
  return rows


def checks_table() -> str:
  readme = (ROOT / "README.md").read_text()
  if "### Output checks per stage" not in readme:
    return ""
  section = readme.split("### Output checks per stage", 1)[1].split("\n#", 1)[0]
  lines = [l for l in section.splitlines() if l.startswith("|") and not re.match(r"^\|[\s:|-]+\|$", l)]
  cells = [[re.sub(r"`([^`]+)`", r"\1", c.strip()) for c in l.strip().strip("|").split("|")] for l in lines]
  return table(cells[0], cells[1:]) if cells else ""


PAGES = {"stage-5": "stage-5/", "stage-6": "stage-6/", "stage-7": "stage-7/", "stage-9": "stage-9/", "stage-10": "stage-10/", "stage-11": "stage-11/"}


def build_hub(out: Path) -> None:
  head = el("tr", "".join(el("th", h) for h in ("stage", "change", "result", "page")))
  body_rows = ""
  for tag, change, result in stage_table():
    key = re.match(r"(stage-\d+)", tag).group(1)
    pg = link("open", PAGES[key]) if key in PAGES else ""
    clean = lambda t: esc(re.sub(r"`([^`]+)`", r"\1", t.replace("**", "")))
    body_rows += el("tr", el("td", esc(tag)) + el("td", clean(change)) + el("td", clean(result)) + el("td", pg))
  final = ""
  if (out / "final" / "index.html").exists():
    final = (el("h2", "Final deployment (live)")
             + el("p", el("b", "Deployed endpoints, warm 2K edit median over 20 photos: 12 steps 6.95 s, TurboTime 8 steps 4.82 s.")
                  + " Steps, size and the other parameters are set per request (defaults 12 / 8 and 2K). "
                    "Requests need the Modal proxy token and a password; without the token they are refused in about 0.3 s "
                    "before any GPU starts.")
             + el("p", el("b", link("Final deployment report", "final/")) + " · "
                  + el("b", link("Zoom and compare tool", "final-tool/"))
                  + " (original, 12 steps and Turbo 8 side by side, synced zoom)", class_="big"))
  body = (final + el("p", el("b", "2K photo edit, 12 steps: 13.38 s with stock code → 6.88 s with all lossless stages (test code). "
                         "TurboTime 8 steps: 4.78 s."), class_="big")
          + el("p", "Every stage page shows the input photo, the outputs before and after, timings and pixel differences. "
                    "Stages 7 and 9 are test code (modal run); the deployed h100-bf16-opt has stages 5 and 8.", class_="note")
          + el("p", link("Main report", REPORT_URL) + " · " + link("Repo (code, results, tags)", REPO_URL))
          + el("h2", "Stages") + el("table", head + body_rows)
          + el("h2", "Whole request: where the seconds go")
          + el("p", "Image generation is only part of a request. These bars split a whole request into its parts, "
                    "using measured numbers only. A part that was not measured is left out and named under its bar. "
                    "Hover a segment for its exact value.", class_="note")
          + el("h3", "Warm container: 2K photo edit, 12 steps (generation phases)")
          + request_charts.section(request_charts.warm_rows())
          + el("h3", "Warm container, deployed endpoint, measured end to end (2048x2048, 12 steps, called from the VPS)")
          + request_charts.section(request_charts.warm_deployed_rows())
          + el("h3", "Cold start: container from zero (scale to zero)")
          + el("p", "Waiting for a container = finding a GPU machine plus restoring the snapshot (or loading the model when "
                    "there is none). Sizes differ by row and are named under each bar.", class_="note")
          + request_charts.section(request_charts.cold_rows())
          + el("h2", "Output checks per stage") + checks_table()
          + el("h2", "At a glance (same photo, same seed)")
          + cards([("input.jpg", "input"), ("stage-5/original_12.jpg", "stock code, 12 steps: 13.38 s"),
                   ("stage-9/both_12.jpg", "all lossless stages, 12 steps: 6.88 s"),
                   ("stage-9/both_turbo_8.jpg", "all lossless + TurboTime, 8 steps: 4.78 s")]))
  (out / "index.html").write_text(page("Ideogram 4.6 Dev: optimisation results", body, back=False)
                                   .replace(el("h1", esc("Ideogram 4.6 Dev: optimisation results")),
                                            el("nav", link("tester", "../")) + el("h1", esc("Ideogram 4.6 Dev: optimisation results"))))


def build_redirects(out: Path) -> None:
  # Old URLs: compare/lossless/ -> stage-7; old root images stay at compare/ root.
  for name, target in (("lossless", "../stage-7/"),):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "index.html").write_text("\x3c!doctype html>\x3cmeta charset=\"utf-8\">" + LT + f'meta http-equiv="refresh" content="0; url={target}">'
                                  + el("title", "moved") + el("p", "Moved to " + link("stage 7", target)))
  for stage, names in (("stage-5", ["input.jpg", "original_4.jpg", "original_12.jpg", "maskfree_sdpa_4.jpg", "maskfree_best_4.jpg",
                                    "compiled_4.jpg", "optimized_12.jpg", "turbo_4.jpg"]),
                       ("stage-6", ["turbo_8.jpg", "turbo_4_rerun.jpg", "whole_default_4.jpg", "whole_default_8.jpg",
                                    "whole_reduce_overhead_4.jpg", "whole_reduce_overhead_8.jpg", "side-by-side.jpg", "detail-crops.jpg"])):
    for n in names:
      src = RESULTS / stage / n
      if src.exists():
        shutil.copy2(src, out / n)


def build_final(out: Path) -> None:
  """Final deployment report (results/final) and the zoom and compare tool (make_compare_tool.py)."""
  final = RESULTS / "final"
  if not (final / "index.html").exists():
    return
  dest = out / "final"
  dest.mkdir(parents=True, exist_ok=True)
  shutil.copytree(final / "web", dest / "web", dirs_exist_ok=True)
  text = (final / "index.html").read_text()
  h1 = "Final deployment report: Ideogram 4.6 Dev on Modal H100" + LT + "/h1>"
  if "final-tool/" not in text and h1 in text:
    text = text.replace(h1, h1 + el("p", el("b", link("Open the zoom and compare tool", "../final-tool/"))
                                    + " (original, 12 steps and Turbo 8 side by side, full size, synced zoom). "
                                    + link("All results", "../")))
  (dest / "index.html").write_text(text)
  sys.path.insert(0, str(ROOT))
  import make_compare_tool  # noqa: PLC0415
  photos = ROOT / "final-photos"
  full = (final / "Final12").is_dir() and (final / "FinalTurbo8").is_dir() and (photos / "originals").is_dir()
  make_compare_tool.main(final, photos, out / "final-tool", full)


def main(out_dir: str) -> None:
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  build_stage5(out / "stage-5")
  build_stage6(out / "stage-6")
  build_stage7(out / "stage-7")
  build_stage9(out / "stage-9")
  build_stage10(out / "stage-10")
  build_stage11(out / "stage-11")
  for d in sorted(RESULTS.glob("stage-*")):  # stages without a custom page: use their own index.html
    if d.name not in PAGES and (d / "index.html").exists():
      shutil.copytree(d, out / d.name, dirs_exist_ok=True)
      PAGES[d.name] = d.name + "/"
  build_final(out)
  build_redirects(out)
  build_hub(out)
  print("built", out)


if __name__ == "__main__":
  main(sys.argv[1] if len(sys.argv) > 1 else "site/out")
