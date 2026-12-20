"""Build the final deployment report page from results/final/summary.json.

  python make_final_page.py results/final final-photos

Writes results/final/index.html plus web-size copies (long side 1024) of every input and output
under results/final/web/, so the page (and the repo) stay small. Full-size outputs stay in
results/final/Final12 and results/final/FinalTurbo8 (not committed).
"""

from __future__ import annotations

import html
import json
import pathlib
import sys

from PIL import Image, ImageOps

H100_PER_SECOND = 0.001192
NAMES = {"Final12": "No LoRA, 12 steps", "FinalTurbo8": "TurboTime LoRA, 8 steps"}


def web_copy(src: pathlib.Path, dst: pathlib.Path) -> str:
  image = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
  image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
  dst.parent.mkdir(parents=True, exist_ok=True)
  image.save(dst, format="JPEG", quality=85)
  return dst.name


def esc(x) -> str:  # noqa: ANN001
  return html.escape(str(x))


def main(folder: pathlib.Path, photos_dir: pathlib.Path) -> None:
  summary = json.loads((folder / "summary.json").read_text())
  web = folder / "web"
  models = summary["models"]
  rows = []
  for i, photo in enumerate(summary["photos"]):
    n = f"{i + 1:02d}"
    web_copy(photos_dir / photo["file"], web / f"in-{n}.jpg")
    cells = [f'<figure><img src="web/in-{n}.jpg" loading="lazy"><figcaption>Input '
             f'{esc(photo.get("width", ""))}{"x" if photo.get("width") else ""}{esc(photo.get("height", ""))}'
             f'</figcaption></figure>']
    for name, result in models.items():
      item = result["items"][i] if i < len(result["items"]) else {}
      if item.get("file"):
        web_copy(folder / item["file"], web / f"{name}-{n}.jpg")
        cells.append(f'<figure><img src="web/{name}-{n}.jpg" loading="lazy"><figcaption>{esc(NAMES.get(name, name))}: '
                     f'{esc(item.get("inference_seconds"))} s, {esc(item.get("width"))}x{esc(item.get("height"))}</figcaption></figure>')
      else:
        cells.append(f'<figure><figcaption>{esc(NAMES.get(name, name))}: {esc(item.get("error", "no output"))}</figcaption></figure>')
    credit = (f'<a href="{esc(photo.get("source", ""))}">{esc(photo.get("title") or "source")}</a> by '
              f'{esc(photo.get("author", "unknown"))}, {esc(photo.get("license", ""))}')
    rows.append(f'<section><h3>{n}. {esc(photo["prompt"])}</h3><p class="c">{credit}</p>'
                f'<div class="g">{"".join(cells)}</div></section>')

  stat_rows, batch_rows = [], []
  for name, result in models.items():
    s = result.get("stats", {})
    br = result.get("build_report") or {}
    stat_rows.append("<tr>" + "".join(f"<td>{esc(x)}</td>" for x in (
      NAMES.get(name, name), result.get("steps"), s.get("first"), s.get("median_after_first"),
      s.get("min"), s.get("max"), s.get("mean"), f'${s.get("gpu_cost_per_image_usd", "")}',
      br.get("attention"), result.get("from_snapshot"))) + "</tr>")
    for row in result.get("batches", []):
      batch_rows.append("<tr>" + "".join(f"<td>{esc(x)}</td>" for x in (
        NAMES.get(name, name), row.get("batch"), row.get("inference_seconds", ""),
        row.get("seconds_per_image", ""),
        f'${row["gpu_cost_per_image_usd"]}' if "gpu_cost_per_image_usd" in row else "",
        row.get("peak_gpu_memory_gb", ""), row.get("error", ""))) + "</tr>")
  phase_rows = []
  for name, result in models.items():
    items = [r for r in result["items"][1:] if r.get("phase_seconds")]
    if not items:
      continue
    keys = sorted({k for r in items for k in r["phase_seconds"]})
    means = {k: round(sum(r["phase_seconds"].get(k, 0) for r in items) / len(items), 3) for k in keys}
    phase_rows.append(f"<tr><td>{esc(NAMES.get(name, name))}</td><td>{esc(json.dumps(means))}</td></tr>")

  cold_html = ""
  cold_file = folder / "cold_and_auth.json"
  if cold_file.exists():
    cold = json.loads(cold_file.read_text())
    trs = []
    for name in models:
      first = cold.get("first_cold_start_building_snapshot", {}).get(name, {})
      restore = cold.get("cold_restore", {}).get(name, {})
      auth = cold.get("auth_check", {}).get(name, {})
      trs.append("<tr>" + "".join(f"<td>{esc(x)}</td>" for x in (
        NAMES.get(name, name), first.get("end_to_end", ""), restore.get("end_to_end", ""),
        restore.get("until_ready", ""), restore.get("inference", ""),
        f'{auth.get("response", {}).get("error", "")} (HTTP {auth.get("http_status", "")})')) + "</tr>")
    cold_html = ("<h2>Cold starts and password check</h2><table><tr><th>endpoint</th><th>first cold start, builds snapshot (s)</th>"
                 "<th>cold restore end to end (s)</th><th>until container ready (s)</th><th>inference (s)</th><th>wrong token</th></tr>"
                 + "".join(trs) + f"</table><p>{esc(cold.get('auth_check', {}).get('note', ''))}</p>")

  page = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Final deployment report</title><style>
body{{font-family:system-ui;margin:24px auto;max-width:1400px;padding:0 16px;background:#111;color:#eee}}
a{{color:#8ab4ff}} .g{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}} figure{{margin:0}}
figure img{{width:100%;border-radius:6px;background:#000}} figcaption{{font-size:13px;color:#bbb}}
td,th{{border:1px solid #333;padding:4px 8px;font-size:13px}} table{{border-collapse:collapse;margin:8px 0 20px}}
.c{{font-size:12px;color:#999;margin:2px 0 8px}} section{{margin:28px 0}}</style>
<h1>Final deployment report: Ideogram 4.6 Dev on Modal H100</h1>
<p>Two standalone endpoints (app ideogram46-final), each one H100 with the text encoder in the same container,
GPU memory snapshots on, password required. Every photo went through each endpoint on one warm container
(one call per endpoint, no restarts between photos). Seed 7, output long side 2048, JPEG.
The TurboTime LoRA is licensed for non-commercial use only: test only.</p>
<h2>Speed per 2K edit (warm)</h2><table><tr><th>endpoint</th><th>steps</th><th>first photo (s)</th>
<th>median after first (s)</th><th>min</th><th>max</th><th>mean</th><th>GPU cost per image</th><th>attention</th><th>container restored more than 5 min after build</th></tr>
{''.join(stat_rows)}</table>
<h2>Where the time goes (mean, warm)</h2><table>{''.join(phase_rows)}</table>
<h2>Batch size test (photo 1, same prompt, one request with N images)</h2>
<table><tr><th>endpoint</th><th>batch</th><th>request seconds</th><th>seconds per image</th><th>GPU cost per image</th><th>peak GPU GB</th><th>error</th></tr>
{''.join(batch_rows)}</table>
<p>GPU cost uses Modal's H100 price of ${H100_PER_SECOND}/s for the generation time only; cold starts, idle seconds and CPU/RAM are extra.</p>
{cold_html}
<h2>All photos: input, prompt, outputs</h2>{''.join(rows)}"""
  (folder / "index.html").write_text(page)
  print("wrote", folder / "index.html")


if __name__ == "__main__":
  main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
