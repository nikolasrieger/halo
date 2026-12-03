"""Budgeted run: baseline eval, traces, one training round, merged-model eval (one H200, detached)."""

import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper"
OUT = "/mnt/halo/final"
INSTR = "Reasoning: concise. Think only as much as the problem needs."
COMMAND = f"""set -e
export WANDB_MODE=disabled
mkdir -p {OUT}
echo "== baseline eval"; date
[ -f {OUT}/base/report.json ] || bash competition/concise-eval.sh thinkingmachines/Inkling-2-Mini {OUT}/base 64 eval
echo "== train data"; date
[ -f {OUT}/train.jsonl ] || python scripts/before_training/generate_arithmetic_chains.py --split train --count 120 --output {OUT}/train.jsonl
[ -f {OUT}/train-traces.jsonl ] || python scripts/inference/generation/local_sample.py --model thinkingmachines/Inkling-2-Mini \
  --prompts {OUT}/train.jsonl --output {OUT}/train-traces.jsonl --num_samples 2 --temperature 1.0 \
  --max_new_tokens 2048 --batch_size 64 --pad_token '<|endoftext|>'
sed -e 's/^gradient_accumulation_steps: .*/gradient_accumulation_steps: 4/' -e 's/^learning_rate: .*/learning_rate: 1.0e-04/' \
  examples/distillation/inkling2/self-distill-inkling2-mini-concise.yaml > {OUT}/train.yaml
echo "== round 1"; date
python scripts/inference/generation/onpolicy_rounds.py --base_model thinkingmachines/Inkling-2-Mini \
  --train_config {OUT}/train.yaml --prompts {OUT}/train.jsonl --traces {OUT}/train-traces.jsonl \
  --output_dir {OUT}/rounds --rounds 1 --prompts_per_round 120 --samples_per_prompt 4 --keep_per_prompt 1 \
  --max_new_tokens 1024 --max_solution_tokens 2048 --batch_size 64 --pad_token '<|endoftext|>' \
  --instruction '{INSTR}'
cat {OUT}/rounds/round_1/round.json
echo "== merged eval"; date
bash competition/concise-eval.sh {OUT}/rounds/round_1/merged {OUT}/round1 64 eval
echo "== done"; date
"""

app = modal.App("halo-inkling2-final")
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


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def run() -> int:
    for subdir in ("hf/datasets", "tmp"):
        Path("/mnt/halo", subdir).mkdir(parents=True, exist_ok=True)
    try:
        return subprocess.run(["bash", "-lc", COMMAND], cwd="/workspace").returncode
    finally:
        volume.commit()


@app.local_entrypoint()
def main() -> None:
    raise SystemExit(run.remote())
