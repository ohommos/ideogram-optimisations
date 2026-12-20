"""CPU check: fast_snapback output is byte-identical to the stock diff_snapback."""
import sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from fast_snapback import diff_snapback as fast
from ideogram4.snapback import diff_snapback as stock

rng = np.random.default_rng(0)
h, w = 2048, 1536
y, x = np.mgrid[0:h, 0:w]
base = ((np.sin(x / 37.0) + np.cos(y / 53.0)) * 60 + 128).astype(np.uint8)
ref = np.stack([base, base[::-1], base[:, ::-1]], -1)

def case(name, boxes, noise=3, shift=0):
  out = ref.astype(np.int16) + shift
  for (a, b, c, d) in boxes:
    out[a:b, c:d] = rng.integers(0, 255, (b - a, d - c, 3))
  out = np.clip(out + rng.integers(-noise, noise + 1, out.shape), 0, 255).astype(np.uint8)
  O, R = Image.fromarray(out), Image.fromarray(ref)
  t = time.time(); s = np.asarray(stock(O, R)); ts = time.time() - t
  t = time.time(); f = np.asarray(fast(O, R)); tf = time.time() - t
  same = np.array_equal(s, f)
  print(f"{name:28s} identical={same}  stock={ts:.3f}s fast={tf:.3f}s")
  return same

ok = all([
  case("face-sized edit", [(600, 1400, 400, 1100)]),
  case("small edit (lips)", [(1100, 1200, 700, 850)]),
  case("edit touching corner", [(0, 300, 1300, 1536)]),
  case("two separate edits", [(100, 300, 100, 300), (1700, 1900, 1200, 1400)]),
  case("whole image changed", [(0, h, 0, w)]),
  case("nothing changed", []),
  case("tiny edit (<50 ring px)", [(1000, 1003, 700, 703)], noise=0),
])
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
