"""Run one shell command from this checkout on a Modal GPU, in the Halo image, with a persistent volume at /mnt/halo.

    modal run examples/distillation/inkling2/modal_job.py --gpu H200 \
        --command "bash examples/distillation/inkling2/concise-reasoning-pilot.sh /mnt/halo/pilot"

The checkout is copied to /workspace over the image's own Halo, so the run uses your code, not the image's release.
Needs a Modal secret named huggingface-secret holding HF_TOKEN. Outputs and the HF cache live on the volume."""

import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[3]
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper"  # the Hopper image: H100 and H200 only

app = modal.App("halo-inkling2-mini-rounds")
image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(REPO, "/workspace", ignore=[".git", "info", "**/__pycache__", "data", "checkpoints", ".env"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _run(command: str) -> int:
    for subdir in ("hf/datasets", "tmp"):
        Path("/mnt/halo", subdir).mkdir(parents=True, exist_ok=True)
    try:
        return subprocess.run(["bash", "-lc", command], cwd="/workspace").returncode
    finally:
        volume.commit()


common = {
    "image": image,
    "volumes": {"/mnt/halo": volume},
    "secrets": [modal.Secret.from_name("huggingface-secret")],
    "timeout": 8 * 3600,
}


@app.function(gpu="H200", **common)
def run_h200(command: str) -> int:
    return _run(command)


@app.function(gpu="H100", **common)
def run_h100(command: str) -> int:
    return _run(command)


@app.local_entrypoint()
def main(command: str, gpu: str = "H200") -> None:
    runner = {"H200": run_h200, "H100": run_h100}[gpu]
    rc = runner.remote(command)
    if rc != 0:
        raise SystemExit(rc)
