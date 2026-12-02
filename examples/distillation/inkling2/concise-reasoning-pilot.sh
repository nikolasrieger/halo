#!/usr/bin/env bash
# Go/no-go pilot for concise-reasoning rounds on Inkling-2-Mini, one GPU, in the Halo image from the repo root:
#   bash examples/distillation/inkling2/concise-reasoning-pilot.sh <out_dir> [eval_rows]
# For each pass count (3, 2, 1) it scores the base model greedily, once as released and once under the concise
# instruction, and writes <out_dir>/pilot.tsv: accuracy per token budget, mean tokens, unfinished share and tokens/s.
# It answers: does Mini reason at length, how fast is in-process generation, and how much accuracy short budgets
# and fewer passes cost before any training.
set -euo pipefail
OUT=${1:?usage: concise-reasoning-pilot.sh <out_dir> [eval_rows]}
ROWS=${2:-200}
MODEL=${MODEL:-thinkingmachines/Inkling-2-Mini}
INSTRUCTION="Reasoning: concise. Think only as much as the problem needs."
BUDGETS="128 256 512 1024 2048 4096"
mkdir -p "$OUT"
python scripts/before_training/generate_arithmetic_chains.py --split eval --count "$ROWS" --output "$OUT/eval.jsonl"
for PASSES in 3 2 1; do
  for MODE in released concise; do
    EXTRA=()
    [[ $MODE == concise ]] && EXTRA=(--instruction "$INSTRUCTION")
    python scripts/inference/generation/local_sample.py --model "$MODEL" --prompts "$OUT/eval.jsonl" \
      --output "$OUT/p$PASSES-$MODE.jsonl" --temperature 0 --max_new_tokens 4096 --batch_size 32 \
      --budgets $BUDGETS --loop_num_passes "$PASSES" --pad_token "<|endoftext|>" "${EXTRA[@]}"
  done
done
python - "$OUT" $BUDGETS <<'PY'
import json, sys
from pathlib import Path
out, budgets = Path(sys.argv[1]), sys.argv[2:]
lines = ["run\t" + "\t".join(f"acc@{b}" for b in budgets)
         + "\tmean_tokens\tmean_tokens_correct\tunfinished\ttokens_per_s"]
for path in sorted(out.glob("p*-*.jsonl.summary.json")):
    s = json.loads(path.read_text())
    acc = "\t".join(f"{v:.3f}" for v in s["accuracy_by_budget"].values())
    correct = s["mean_tokens_correct"]
    lines.append(f"{path.name.split('.')[0]}\t{acc}\t{s['mean_tokens']:.0f}\t"
                 f"{'-' if correct is None else f'{correct:.0f}'}\t{s['unfinished_share']:.3f}\t{s['tokens_per_second']:.0f}")
(out / "pilot.tsv").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
