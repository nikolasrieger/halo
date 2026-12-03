"""Step 2: one small real on-policy round on Inkling-2-Mini, one H200."""

import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper"
OUT = "/mnt/halo/step2"
COMMAND = f"""set -e
export WANDB_MODE=disabled
mkdir -p {OUT}
[ -f {OUT}/train.jsonl ] || python scripts/before_training/generate_arithmetic_chains.py --split train --count 40 --output {OUT}/train.jsonl
[ -f {OUT}/train-traces.jsonl ] || python scripts/inference/generation/local_sample.py --model thinkingmachines/Inkling-2-Mini \
  --prompts {OUT}/train.jsonl --output {OUT}/train-traces.jsonl --num_samples 2 --temperature 1.0 \
  --max_new_tokens 2048 --batch_size 32 --pad_token '<|endoftext|>'
python scripts/inference/generation/onpolicy_rounds.py --base_model thinkingmachines/Inkling-2-Mini \
  --train_config examples/distillation/inkling2/self-distill-inkling2-mini-concise.yaml \
  --prompts {OUT}/train.jsonl --traces {OUT}/train-traces.jsonl --output_dir {OUT}/rounds_b \
  --rounds 1 --prompts_per_round 24 --samples_per_prompt 4 --keep_per_prompt 2 --max_new_tokens 1024 \
  --max_solution_tokens 2048 --pad_token '<|endoftext|>' \
  --instruction 'Reasoning: concise. Think only as much as the problem needs.'
cat {OUT}/rounds_b/round_1/round.json
"""

app = modal.App("halo-inkling2-step2")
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
    .add_local_dir(REPO, "/workspace", ignore=[".git", "info", "**/__pycache__", "data", "checkpoints", ".env", "modal_out"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=int(2.5 * 3600))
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
