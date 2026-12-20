"""Standalone weight download (same volume/logic as modal_app.download), so it does not
need the ideogram-tester secret that the web function references."""
import modal

WEIGHTS_ROOT = "/weights"
PIPELINE_REPOS = {
  "bf16": "ideogram-ai/Ideogram-4.6-dev",
  "fp8": "ideogram-ai/Ideogram-4.6-dev-fp8",
  "nf4": "ideogram-ai/Ideogram-4.6-dev-nf4",
}
COMFY_REPO = "ideogram-ai/Ideogram-4.6-dev-Comfy"
COMFY_FILES = [
  "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
  "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
  "vae/flux2-vae.safetensors",
]
download_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]>=0.26")

app = modal.App("ideogram46-download")
weights = modal.Volume.from_name("ideogram46-weights", create_if_missing=True)


@app.function(image=download_image, volumes={WEIGHTS_ROOT: weights},
              secrets=[modal.Secret.from_name("huggingface")], timeout=3 * 3600)
def download(which: str = "bf16,fp8,nf4,int8") -> None:
  import os
  from huggingface_hub import hf_hub_download, snapshot_download

  token = os.environ["HF_TOKEN"]
  for name in which.split(","):
    if name == "int8":
      for path in COMFY_FILES:
        print(f"Downloading {COMFY_REPO}/{path} ...", flush=True)
        hf_hub_download(COMFY_REPO, path, local_dir=f"{WEIGHTS_ROOT}/int8", token=token)
    else:
      repo = PIPELINE_REPOS[name]
      print(f"Downloading {repo} ...", flush=True)
      snapshot_download(repo_id=repo, local_dir=f"{WEIGHTS_ROOT}/{name}",
                        ignore_patterns=["magic_prompt_lora/*", "*.md", "assets/*"], token=token)
    weights.commit()
    print(f"Done: {name}", flush=True)
