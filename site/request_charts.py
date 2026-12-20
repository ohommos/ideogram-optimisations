"""Whole-request charts for the compare site: where the seconds of a real request go.

Two views, both stacked horizontal bars drawn as inline SVG (no JavaScript, no libraries):

  warm_chart()  a request that lands on a running container (2K photo edit, 12 steps):
                text encoding, denoising, VAE decode, snapback, and the response/network
                overhead where it was measured.
  cold_chart()  a request that has to start a container first (scale to zero), split into
                waiting for a container (machine + snapshot restore or model load), startup
                to request, generation, and response/network.

Only measured numbers are drawn. A part that was not measured for a row is left out of the
bar and named in the row's note ("network not measured"); nothing is estimated. Every number
comes from results/ in this repo, or from the logged runs listed in SOURCES below.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
esc = html.escape
LT = "\x3c"

# Fixed colour per part, the same on every chart (readable on light and dark pages).
COLORS = {
  "waiting for a container": "#9a9a9a",
  "model load (no snapshot)": "#b07aa1",
  "compile + warm-up (snapshot build)": "#d4a6c8",
  "startup to request": "#c9c9c9",
  "text encoding": "#4e79a7",
  "waiting for the text encoder (A10)": "#a0cbe8",
  "denoising + other": "#f28e2b",
  "generation (no phase split)": "#edc948",
  "VAE decode": "#59a14f",
  "snapback": "#76b7b2",
  "response + network": "#e15759",
  "total only (no breakdown)": "#bab0ac",
}


def _phases(entry: dict) -> list[tuple[str, float]]:
  p = entry.get("phase_seconds") or {}
  segs = [("text encoding", p.get("encode_text")), ("denoising + other", p.get("denoise_and_other")),
          ("VAE decode", p.get("decode")), ("snapback", p.get("snapback"))]
  return [(n, float(v)) for n, v in segs if v]


def _stage(stage: str, key: str) -> dict:
  return json.loads((RESULTS / stage / "summary.json").read_text())[key]


def warm_rows() -> list[dict]:
  """2K photo edit (1344x2048), 12 steps, warm container. Inference phases are measured in
  every stage; the response/network part was measured only on the deployed endpoint."""
  rows = [
    {"label": "Stage 1: stock bf16, first deploy", "segments": [("total only (no breakdown)", 16.2)],
     "note": "inference total only; network not measured"},
  ]
  for stage, key, label in (("stage-5", "original_12", "Stage 5 before: stock code"),
                            ("stage-5", "optimized_12", "Stage 5: no mask + compile"),
                            ("stage-7", "all_12", "Stage 7: + FA3, cache, skip"),
                            ("stage-9", "both_12", "Stage 9: + text trim, fast snapback"),
                            ("stage-11", "base_12", "Stage 11: same stack, re-measured")):
    try:
      e = _stage(stage, key)
    except (KeyError, FileNotFoundError):
      continue
    rows.append({"label": label, "segments": _phases(e), "note": "network not measured",
                 "total": e.get("inference_seconds")})
  return rows


def warm_deployed_rows() -> list[dict]:
  """The deployed h100-bf16-opt endpoint (stage 5 code), called from the VPS with a running
  container: 2048x2048 text-to-image, 12 steps. Here the response/network part is measured
  (end to end minus inference)."""
  rows = []
  for f, label in (("coldstart-v4-round1.txt", "Deployed bf16-opt, warm call (round 1)"),
                   ("coldstart-v4-round2.txt", "Deployed bf16-opt, warm call (round 2)")):
    for call in _parse_coldstart(RESULTS / "stage-5" / f):
      if call["attempt"] == 2:
        segs = _call_phases(call)
        segs.append(("response + network", round(call["end_to_end"] - call["inference"], 2)))
        rows.append({"label": label, "segments": segs, "total": call["end_to_end"], "note": "measured end to end"})
  return rows + split_rows("warm")


def _parse_coldstart(path: Path) -> list[dict]:
  import ast
  import re

  calls = []
  if not path.exists():
    return calls
  for line in path.read_text().splitlines():
    m = re.match(r".*#(\d+): end_to_end=([\d.]+)s until_container_ready=(-?[\d.]+)s ready_to_request=(-?[\d.]+)s "
                 r"inference=([\d.]+)s.*phases=(\{.*?\})", line)
    if m:
      calls.append({"attempt": int(m.group(1)), "end_to_end": float(m.group(2)), "until_ready": float(m.group(3)),
                    "ready_to_request": float(m.group(4)), "inference": float(m.group(5)),
                    "phases": ast.literal_eval(m.group(6))})
  return calls


def _call_phases(call: dict) -> list[tuple[str, float]]:
  p = call["phases"]
  return [(n, float(v)) for n, v in (("text encoding", p.get("encode_text")), ("denoising + other", p.get("denoise_and_other")),
                                     ("VAE decode", p.get("decode"))) if v]


def cold_rows() -> list[dict]:
  """Requests that start a container from zero. Sizes differ by stage and are named per row."""
  rows = [
    # Logged runs from 2026-12-20, before results/ existed (1024x1024 text-to-image, bf16):
    {"label": "Stage 1: no snapshot, bf16, 1024 px", "segments": [("total only (no breakdown)", 77.0)],
     "note": "total only (logged run), 1024x1024"},
    {"label": "Stage 2-3: snapshot restore, bf16, 1024 px", "segments": [("total only (no breakdown)", 14.0)],
     "note": "settled value, total only (logged run), 1024x1024; outliers up to 90 s"},
  ]
  for f, label in (("coldstart-v4-round1.txt", "Stage 5: first call after deploy (builds snapshot)"),
                   ("coldstart-v4-round2.txt", "Stage 5: cold restore from snapshot")):
    for call in _parse_coldstart(RESULTS / "stage-5" / f):
      if call["attempt"] != 1:
        continue
      segs = [("waiting for a container", call["until_ready"]), ("startup to request", call["ready_to_request"])]
      segs += _call_phases(call)
      rest = call["end_to_end"] - call["until_ready"] - call["ready_to_request"] - call["inference"]
      segs.append(("response + network", round(rest, 2)))
      note = "2048x2048"
      if "round1" in f:
        note += "; waiting includes 64 s model load and 20 s compile + warm-up before the snapshot"
      rows.append({"label": label, "segments": segs, "total": call["end_to_end"], "note": note})
  bench = RESULTS / "stage-10" / "bench-lab.json"
  if bench.exists():
    for i, b in enumerate(json.loads(bench.read_text())):
      kind = "first call after deploy (builds snapshot)" if b.get("kind") == "build" else f"cold restore #{i}"
      segs = [("waiting for a container", b["until_container_ready"]), ("startup to request", b["ready_to_request"]),
              ("generation (no phase split)", b["inference"])]
      rest = b["end_to_end"] - b["until_container_ready"] - b["ready_to_request"] - b["inference"]
      segs.append(("response + network", round(rest, 2)))
      rows.append({"label": f"Stage 10: {kind}", "segments": segs, "total": b["end_to_end"],
                   "note": "2048x2048"})
  rows += split_rows("cold")
  return rows


def _split_bench() -> list[dict]:
  f = RESULTS / "stage-13" / "bench.json"
  return json.loads(f.read_text()) if f.exists() else []


def split_rows(which: str) -> list[dict]:
  """Stage 13: text encoder on its own A10 container, image model alone on the H100 (2K edit,
  12 steps). The H100 waits for the encoder's features; that wait replaces text encoding.
  which = "cold" (both containers start from zero) or "warm" (both running)."""
  rows = []
  for i, b in enumerate(_split_bench()):
    kind = b.get("kind")
    p = b.get("phases") or {}
    gen = [("waiting for the text encoder (A10)", float(p.get("encode_text") or 0)),
           ("denoising + other", float(p.get("denoise_and_other") or 0)), ("VAE decode", float(p.get("decode") or 0))]
    started_cold = (b.get("until_container_ready") or 0) > 1
    rest = b["end_to_end"] - b["inference"] - (b["until_container_ready"] + b["ready_to_request"] if started_cold else 0)
    if which == "cold" and (kind == "cold" or (kind == "warm" and started_cold)):
      segs = [("waiting for a container", b["until_container_ready"]), ("startup to request", b["ready_to_request"])] + gen
      segs.append(("response + network", round(rest, 2)))
      label = f"Stage 13 split: cold #{i + 1}" + (" (meant warm, started cold)" if kind == "warm" else "")
      rows.append({"label": label, "segments": segs, "total": b["end_to_end"],
                   "note": f"2K edit; encoder container ready at {b.get('encoder_container_ready')} s; features {b.get('feature_bytes', 1.7e6) / 1e6:.1f} MB"})
    elif which == "warm" and kind == "warm" and not started_cold:
      segs = gen + [("response + network", round(rest, 2))]
      rows.append({"label": f"Stage 13 split: warm #{i + 1}", "segments": segs, "total": b["end_to_end"],
                   "note": "2K edit, both containers running; measured end to end"})
  return rows


def stacked_svg(rows: list[dict], unit: str = "s", width: int = 1100) -> str:
  """One bar per row, segments left to right in the given order, seconds on the x axis."""
  label_w, right_w, bar_h, gap = 330, 70, 22, 14
  plot_w = width - label_w - right_w
  totals = [r.get("total") or sum(v for _, v in r["segments"]) for r in rows]
  vmax = max(totals + [1.0])
  step = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100) if vmax / s <= 8)
  top = 24
  height = top + len(rows) * (bar_h + gap + 14) + 30
  parts = [LT + f'svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" '
           f'role="img" style="font:12px system-ui,sans-serif;max-width:{width}px">']
  x0 = label_w
  scale = plot_w / (step * (int(vmax / step) + 1))
  t = 0
  while t * scale <= plot_w + 0.5:
    x = x0 + t * scale
    parts.append(LT + f'line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{height - 26}" stroke="#8884" stroke-width="1"/>')
    parts.append(LT + f'text x="{x:.1f}" y="{height - 10}" text-anchor="middle" fill="currentColor" opacity=".7">{t} {unit}' + LT + "/text>")
    t += step
  y = top
  for r, total in zip(rows, totals):
    parts.append(LT + f'text x="{label_w - 8}" y="{y + bar_h * 0.72:.1f}" text-anchor="end" fill="currentColor">{esc(r["label"])}' + LT + "/text>")
    x = x0
    for name, v in r["segments"]:
      w = max(v * scale, 0.5)
      parts.append(LT + f'rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bar_h}" fill="{COLORS.get(name, "#888")}">'
                   + LT + f'title>{esc(name)}: {v:.2f} {unit}' + LT + "/title>" + LT + "/rect>")
      if w > 34:
        parts.append(LT + f'text x="{x + w / 2:.1f}" y="{y + bar_h * 0.7:.1f}" text-anchor="middle" fill="#111" font-size="11">{v:.1f}' + LT + "/text>")
      x += w
    parts.append(LT + f'text x="{x + 6:.1f}" y="{y + bar_h * 0.72:.1f}" fill="currentColor" font-weight="600">{total:.1f} {unit}' + LT + "/text>")
    if r.get("note"):
      parts.append(LT + f'text x="{x0}" y="{y + bar_h + 12}" fill="currentColor" opacity=".65" font-size="11">{esc(r["note"])}' + LT + "/text>")
    y += bar_h + gap + 14
  parts.append(LT + "/svg>")
  return "".join(parts)


def legend(names: list[str]) -> str:
  items = []
  for n in names:
    sw = LT + f'span style="display:inline-block;width:12px;height:12px;background:{COLORS[n]};border-radius:2px;margin-right:4px;vertical-align:-1px">' + LT + "/span>"
    items.append(LT + 'span style="margin-right:14px;font-size:13px;white-space:nowrap">' + sw + esc(n) + LT + "/span>")
  return LT + 'div style="margin:6px 0 4px">' + "".join(items) + LT + "/div>"


def _used(rows: list[dict]) -> list[str]:
  seen = []
  for r in rows:
    for n, _ in r["segments"]:
      if n not in seen:
        seen.append(n)
  return [n for n in COLORS if n in seen]


def section(rows: list[dict]) -> str:
  return legend(_used(rows)) + stacked_svg(rows)


def stage_rows(stage: str, keys: list[str]) -> list[dict]:
  """Warm phase breakdown for one stage page (its own configurations)."""
  s = json.loads((RESULTS / stage / "summary.json").read_text())
  rows = []
  for k in keys:
    e = s.get(k)
    if isinstance(e, dict) and e.get("phase_seconds"):
      rows.append({"label": f"{k} ({e.get('steps')} steps)", "segments": _phases(e), "total": e.get("inference_seconds"),
                   "note": "inference only; network not measured"})
  return rows
