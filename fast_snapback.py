"""Bit-exact, faster replacement for ideogram4.snapback.diff_snapback (default arguments).

Snapback runs on the CPU after the GPU finishes, while the H100 sits idle and billed.
At 2048x1536 it takes ~0.7 s on one fast core; most of that is a 121x121 elliptical
dilation and two full-image Lab conversions. Only pixels within `feather` px of the
changed region can differ from the reference, so everything after the change mask is
computed on that region's bounding box plus a margin (the cheap distance transform still
runs on the full image, because its float rounding depends on the scan's start). Output is byte-identical to the
stock function (checked by test_fast_snapback.py): pointwise ops give the same values on
a crop, the ring pixels come out in the same order (so the same float32 means), and
pixels outside the box blend to exactly the reference, as in the stock code.

Use: from fast_snapback import install; install()  (patches the pipeline's import).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from ideogram4 import snapback as _stock


def diff_snapback(output: Image.Image, reference: Image.Image, mask: Image.Image | None = None,
                  *, change_thr: float = _stock.CHANGE_THRESHOLD, blur: float = _stock.BLUR,
                  feather: float = _stock.FEATHER, shade_match: bool = True,
                  change_reference: Image.Image | None = None) -> Image.Image:
  if mask is not None or change_reference is not None or feather <= 0:
    return _stock.diff_snapback(output, reference, mask, change_thr=change_thr, blur=blur,
                                feather=feather, shade_match=shade_match,
                                change_reference=change_reference)
  out = np.asarray(output.convert("RGB"), np.float32)
  ref_img = reference.convert("RGB")
  if ref_img.size != output.size:
    ref_img = ref_img.resize(output.size, Image.Resampling.LANCZOS)
  ref = np.asarray(ref_img, np.float32)

  d: Any = np.abs(out - ref).mean(-1)
  if blur > 0:
    d = cv2.GaussianBlur(d, (0, 0), blur)
  core_full = (d >= change_thr).astype(np.uint8)
  if not core_full.any():  # nothing changed: stock blends with a == 0 everywhere
    return Image.fromarray(ref.clip(0, 255).astype(np.uint8))

  ksz = 2 * max(int(round(feather)), 1) + 1
  margin = max(int(np.ceil(feather)), ksz // 2) + 2
  rows = np.flatnonzero(core_full.any(1))
  cols = np.flatnonzero(core_full.any(0))
  h, w = core_full.shape
  y0, y1 = max(rows[0] - margin, 0), min(rows[-1] + margin + 1, h)
  x0, x1 = max(cols[0] - margin, 0), min(cols[-1] + margin + 1, w)
  core = np.ascontiguousarray(core_full[y0:y1, x0:x1])
  o = out[y0:y1, x0:x1]
  r = ref[y0:y1, x0:x1]

  # Full-image distance transform (cheap, ~20 ms): on a crop its float rounding differs.
  dist = cv2.distanceTransform(1 - core_full, cv2.DIST_L2, 5)[y0:y1, x0:x1]
  a = np.clip(1.0 - dist / feather, 0.0, 1.0)
  a = a * a * (3 - 2 * a)

  if shade_match:
    ring = cv2.dilate(
      core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    ).astype(bool) & ~core.astype(bool)
    if ring.sum() > 50:
      lo_lab = _stock._to_lab(o.astype(np.uint8))
      lr_lab = _stock._to_lab(r.astype(np.uint8))
      for c in range(3):
        lo_lab[..., c] += float(lr_lab[..., c][ring].mean() - lo_lab[..., c][ring].mean())
      o = np.asarray(_stock._from_lab(lo_lab), np.float32)

  res = ref.copy()
  res[y0:y1, x0:x1] = r * (1 - a[..., None]) + o * a[..., None]
  return Image.fromarray(res.clip(0, 255).astype(np.uint8))


ENABLED = True  # False: the stock function (for A/B timing)
LAST_SECONDS = 0.0  # wall time of the most recent snapback call


def _timed(output, reference, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
  global LAST_SECONDS
  import time

  started = time.time()
  fn = diff_snapback if ENABLED else _stock.diff_snapback
  try:
    return fn(output, reference, *args, **kwargs)
  finally:
    LAST_SECONDS = time.time() - started


def install() -> None:
  """Route the pipeline's snapback through this module (toggle with ENABLED)."""
  from ideogram4 import pipeline_ideogram4_6

  pipeline_ideogram4_6.diff_snapback = _timed
