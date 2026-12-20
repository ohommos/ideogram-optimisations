"""RunPod Serverless worker for Ideogram 4.6 Dev (same request format as the Modal endpoint).

Env: WEIGHTS_DIR (default /runpod-volume/ideogram46/fp8), ENDPOINT_LABEL.
The model loads at startup, so FlashBoot snapshots include it.
"""

import os

import runpod

from engine import Engine

ENGINE = Engine(
  os.environ.get("WEIGHTS_DIR", "/runpod-volume/ideogram46/fp8"),
  os.environ.get("ENDPOINT_LABEL", "runpod-fp8"),
)


def handler(job):
  return ENGINE.run(job["input"])


runpod.serverless.start({"handler": handler})
