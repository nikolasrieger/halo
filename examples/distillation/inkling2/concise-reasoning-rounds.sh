#!/usr/bin/env bash
# Concise-reasoning on-policy rounds for Inkling-2-Mini on one GPU, in the Halo image from the repo root:
#   bash examples/distillation/inkling2/concise-reasoning-rounds.sh <out_dir> [loop_num_passes]
# 1. train prompts (the generator's train split), 2. long verified traces from the base, the teacher's privileged
# solutions, 3. three rounds of sample -> verify -> self_distill.py -> merge. Each round writes a merged bf16 model of
# about 53 GB, so put <out_dir> on a large scratch volume.
set -euo pipefail
OUT=${1:?usage: concise-reasoning-rounds.sh <out_dir> [loop_num_passes]}
PASSES=${2:-3}
MODEL=${MODEL:-thinkingmachines/Inkling-2-Mini}
PAD="<|endoftext|>"
INSTRUCTION="Reasoning: concise. Think only as much as the problem needs."
mkdir -p "$OUT"
python scripts/before_training/generate_arithmetic_chains.py --split train --count 3000 --output "$OUT/train.jsonl"
[[ -f "$OUT/train-traces.jsonl" ]] || python scripts/inference/generation/local_sample.py --model "$MODEL" \
  --prompts "$OUT/train.jsonl" --output "$OUT/train-traces.jsonl" --num_samples 2 --temperature 1.0 \
  --max_new_tokens 4096 --pad_token "$PAD"
python scripts/inference/generation/onpolicy_rounds.py --base_model "$MODEL" \
  --train_config examples/distillation/inkling2/self-distill-inkling2-mini-concise.yaml \
  --prompts "$OUT/train.jsonl" --traces "$OUT/train-traces.jsonl" --output_dir "$OUT/rounds-p$PASSES" \
  --rounds 3 --prompts_per_round 1000 --samples_per_prompt 4 --keep_per_prompt 2 --max_new_tokens 2048 \
  --max_solution_tokens 3072 --pad_token "$PAD" --instruction "$INSTRUCTION" --loop_num_passes "$PASSES"
