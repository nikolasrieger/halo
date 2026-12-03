"""Step 3: the merged round-1 model on step 1's eval set, same settings."""

import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper"
OUT = "/mnt/halo/step3"
EVAL = "/mnt/halo/step1/eval.jsonl"
MODEL = "/mnt/halo/step2/rounds_b/round_1/merged"
COMMAND = f"""set -e
mkdir -p {OUT}
python scripts/inference/generation/local_sample.py --model {MODEL} \
  --prompts {EVAL} --output {OUT}/s.jsonl --temperature 0 --max_new_tokens 1024 --batch_size 16 \
  --budgets 256 512 1024 --pad_token '<|endoftext|>' \
  --instruction 'Reasoning: concise. Think only as much as the problem needs.'
cat {OUT}/s.jsonl.summary.json
"""

app = modal.App("halo-inkling2-step3")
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


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def run() -> int:
    for subdir in ("hf/datasets", "tmp"):
        Path("/mnt/halo", subdir).mkdir(parents=True, exist_ok=True)
    try:
        return subprocess.run(["bash", "-lc", COMMAND], cwd="/workspace").returncode
    finally:
        volume.commit()


@app.local_entrypoint()
def main() -> None:
    rc = run.remote()
    if rc != 0:
        raise SystemExit(rc)
