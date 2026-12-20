"""Build results/stage-N/index.html: input photo, every output, x10 difference maps vs the
stage baseline, and the timing table from summary.json.
  python make_stage_page.py results/stage-10 "Stage 10: ..." results/stage-6/input.jpg"""
import html
import json
import pathlib
import shutil
import sys

import numpy as np
from PIL import Image

folder, title, input_path = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
summary = json.loads((folder / "summary.json").read_text())
shutil.copyfile(input_path, folder / "input.jpg")
stages = [k for k, v in summary.items() if isinstance(v, dict) and "inference_seconds" in v]


def base_of(key):
  return "base_12" if key.endswith("_12") else "base_turbo_8"


cards = ['<figure><img src="input.jpg" loading="lazy"><figcaption>input</figcaption></figure>']
for key in stages:
  v = summary[key]
  cards.append(f'<figure><img src="{key}.jpg" loading="lazy"><figcaption>{key}: {v["inference_seconds"]} s</figcaption></figure>')
diffs = []
for key in stages:
  base = base_of(key)
  if key == base or base not in summary:
    continue
  a = np.asarray(Image.open(folder / f"{key}.jpg").convert("RGB"), np.int16)
  b = np.asarray(Image.open(folder / f"{base}.jpg").convert("RGB"), np.int16)
  d = np.clip(np.abs(a - b).max(-1) * 10, 0, 255).astype(np.uint8)
  Image.fromarray(d).save(folder / f"diff_{key}.png")
  p = summary.get("pixel_diffs", {}).get(f"{key}_vs_{base}", {})
  diffs.append(f'<figure><img src="diff_{key}.png" loading="lazy"><figcaption>{key} vs {base}, x10 (mean {p.get("mean")}, max {p.get("max")})</figcaption></figure>')
rows = []
for key in stages:
  v = summary[key]
  s = summary.get("speed_vs_base", {}).get(f"{key}_vs_{base_of(key)}", {})
  rows.append("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in (
    key, v.get("steps"), v["inference_seconds"], v.get("rep_seconds"),
    s.get("saved", ""), json.dumps(v.get("phase_seconds")), v.get("peak_gpu_memory_gb"))) + "</tr>")
extra = {k: summary[k] for k in ("png_test", "autotune_compile_seconds", "attention", "torch") if k in summary}
page = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>body{{font-family:system-ui;margin:24px;max-width:1400px}}
.g{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}} figure{{margin:0}}
figure img{{width:100%;border:1px solid #ccc;border-radius:6px;background:#000}} td,th{{border:1px solid #ddd;padding:4px 8px;font-size:13px}}
table{{border-collapse:collapse}}</style><h1>{html.escape(title)}</h1>
<p>Prompt: make the jacket bright red, keep everything else the same. Seed 7, output 1344×2048, H100 80GB.
Each stage: one warm-up, two timed runs, fastest shown. Difference maps are black where the pixels match the baseline.</p>
<h2>Input and outputs</h2><div class="g">{''.join(cards)}</div>
<h2>Difference vs baseline (x10)</h2><div class="g">{''.join(diffs)}</div>
<h2>Timings</h2><table><tr><th>stage</th><th>steps</th><th>seconds</th><th>runs</th><th>saved vs base (s)</th><th>phases</th><th>peak GPU GB</th></tr>{''.join(rows)}</table>
<pre>{html.escape(json.dumps(extra, indent=2))}</pre>"""
(folder / "index.html").write_text(page)
print("wrote", folder / "index.html", len(stages), "stages")
