#!/usr/bin/env bash
# Reproduce the two measured rounds from a clean checkout in the Halo Hopper image.
set -euo pipefail
OUT=${1:?absolute output directory outside the checkout}
python - "$OUT" <<'PY'
import sys
from pathlib import Path
out = Path(sys.argv[1])
if not out.is_absolute() or out.resolve().is_relative_to(Path.cwd().resolve()):
    raise ValueError("Training outputs must be absolute and outside the checkout")
if out.exists() and any(out.iterdir()):
    raise FileExistsError("Use an empty output directory for an exact fresh reproduction")
out.mkdir(parents=True, exist_ok=True)
PY
export WANDB_MODE=disabled
python scripts/before_training/generate_arithmetic_chains.py \
    --split train --seed 0 --count 120 --output "$OUT/train.jsonl"
python scripts/inference/generation/local_sample.py \
    --model thinkingmachines/Inkling-2-Mini --prompts "$OUT/train.jsonl" \
    --output "$OUT/train-traces.jsonl" --num_samples 2 --temperature 1.0 \
    --max_new_tokens 2048 --batch_size 64 --pad_token '<|endoftext|>' --seed 0
python - "$OUT/train.yaml" <<'PY'
import sys
from pathlib import Path
import yaml
config = yaml.safe_load(Path('examples/distillation/inkling2/self-distill-inkling2-mini-concise.yaml').read_text())
config.update(gradient_accumulation_steps=4, learning_rate=1e-4, report_to='none')
Path(sys.argv[1]).write_text(yaml.safe_dump(config, sort_keys=False))
PY
python scripts/inference/generation/onpolicy_rounds.py \
    --base_model thinkingmachines/Inkling-2-Mini --train_config "$OUT/train.yaml" \
    --prompts "$OUT/train.jsonl" --traces "$OUT/train-traces.jsonl" \
    --output_dir "$OUT/rounds" --rounds 1 --prompts_per_round 120 \
    --samples_per_prompt 4 --keep_per_prompt 1 --max_new_tokens 1024 \
    --max_solution_tokens 2048 --batch_size 64 --pad_token '<|endoftext|>' --seed 0 \
    --instruction 'Reasoning: concise. Think only as much as the problem needs.'
python scripts/inference/generation/onpolicy_rounds.py \
    --base_model "$OUT/rounds/round_1/merged" --train_config "$OUT/train.yaml" \
    --prompts "$OUT/train.jsonl" --traces "$OUT/train-traces.jsonl" \
    --output_dir "$OUT/rounds2" --rounds 1 --prompts_per_round 80 \
    --samples_per_prompt 4 --keep_per_prompt 1 --max_new_tokens 1024 \
    --max_solution_tokens 2048 --batch_size 64 --pad_token '<|endoftext|>' --seed 1 \
    --instruction 'Reasoning: concise. Think only as much as the problem needs.'
