"""Build the side-by-side comparison tool for the final deployment report.

  python make_compare_tool.py results/final final-photos OUT_DIR [--full]

Writes OUT_DIR/index.html and OUT_DIR/img/. Each sample shows the original photo, the 12-step
output and the Turbo 8 output with one shared zoom and pan (wheel / pinch / drag, double-click
to zoom), or one image at a time in "Flip" mode (keys 1 2 3 or tap) to spot small differences.
--full copies full-size outputs (2048 px) and the originals resized to the same size;
without it, the 1024 px web copies in results/final/web are used (small, for a hosted page).
"""

from __future__ import annotations

import json
import pathlib
import shutil
import sys

from PIL import Image, ImageOps

NAMES = {"Final12": "BF16, 12 steps", "FinalTurbo8": "TurboTime LoRA, 8 steps"}


def main(folder: pathlib.Path, photos: pathlib.Path, out: pathlib.Path, full: bool) -> None:
  summary = json.loads((folder / "summary.json").read_text())
  img = out / "img"
  img.mkdir(parents=True, exist_ok=True)
  models = list(summary["models"])
  samples = []
  for i, photo in enumerate(summary["photos"]):
    n = f"{i + 1:02d}"
    outputs = []
    size = None
    for name in models:
      item = summary["models"][name]["items"][i]
      src = folder / item["file"] if full else folder / "web" / f"{name}-{n}.jpg"
      shutil.copyfile(src, img / f"{name}-{n}.jpg")
      size = size or Image.open(src).size
      outputs.append({"label": NAMES.get(name, name), "src": f"img/{name}-{n}.jpg",
                      "seconds": item.get("inference_seconds")})
    if full:  # original at exactly the output's size, so the panes line up pixel for pixel
      original = ImageOps.exif_transpose(Image.open(photos / photo["file"])).convert("RGB")
      original = original.resize(size, Image.Resampling.LANCZOS)
      original.save(img / f"in-{n}.jpg", quality=92)
    else:
      shutil.copyfile(folder / "web" / f"in-{n}.jpg", img / f"in-{n}.jpg")
    samples.append({"n": n, "prompt": photo["prompt"], "source": photo.get("source", ""),
                    "author": photo.get("author", ""), "license": photo.get("license", ""),
                    "w": size[0], "h": size[1],
                    "images": [{"label": "Original", "src": f"img/in-{n}.jpg"}] + outputs})
  stats = {NAMES.get(k, k): v.get("stats", {}) for k, v in summary["models"].items()}
  batches = {NAMES.get(k, k): [{key: r.get(key) for key in ("batch", "seconds_per_image", "peak_gpu_memory_gb")}
                               for r in v.get("batches", [])] for k, v in summary["models"].items()}
  cold_file = folder / "cold_and_auth.json"
  cold = json.loads(cold_file.read_text()).get("cold_restore", {}) if cold_file.exists() else {}
  cold = {NAMES.get(k, k): {"end_to_end": v.get("end_to_end"), "until_ready": v.get("until_ready")}
          for k, v in cold.items()}
  template = (pathlib.Path(__file__).parent / "compare_tool.html").read_text()
  page = template.replace("/*DATA*/null", json.dumps({"samples": samples, "stats": stats, "batches": batches, "cold": cold}))
  (out / "index.html").write_text(page)
  print("wrote", out / "index.html", len(samples), "samples", "full size" if full else "web size")


if __name__ == "__main__":
  args = [a for a in sys.argv[1:] if not a.startswith("--")]
  main(pathlib.Path(args[0]), pathlib.Path(args[1]), pathlib.Path(args[2]), "--full" in sys.argv)
