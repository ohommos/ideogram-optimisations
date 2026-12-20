"""CPU-only probe of fa3_image: torch/CUDA versions and which FA3 hub variant would load."""
import modal

FA3_REPO = "kernels-community/flash-attn3"
if modal.is_local():
  from modal_app import fa3_image
else:
  fa3_image = None

app = modal.App("ideogram46-fa3-probe")


@app.function(image=fa3_image, cpu=1, timeout=600)
def probe() -> dict:
  import torch
  out = {"torch": torch.__version__, "cuda": torch.version.cuda}
  try:
    from kernels.utils import build_variants  # name varies by version
    out["variants"] = build_variants()
  except Exception as e:  # noqa: BLE001
    out["variants_err"] = repr(e)[:200]
  try:
    from kernels import get_kernel
    try:
      k = get_kernel(FA3_REPO, version=1)
      out["how"] = "version=1"
    except Exception as e1:  # noqa: BLE001
      out["v1_err"] = repr(e1)[:400]
      k = get_kernel(FA3_REPO, revision="main")
      out["how"] = "revision=main"
    out["file"] = getattr(k, "__file__", "")
    out["loaded"] = str(k)
    out["has_flash_attn_func"] = hasattr(k, "flash_attn_func")
  except Exception as e:  # noqa: BLE001
    out["load_err"] = repr(e)[:600]
  return {k: str(v)[:800] for k, v in out.items()}


@app.local_entrypoint()
def main():
  print(probe.remote())
