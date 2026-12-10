#!/usr/bin/env bash
# One command that scores a model on concise arithmetic reasoning: accuracy within 256/512/1024 tokens and mean
# tokens, over the sampling seeds in $SEEDS (default 0 1 2), on items from the arithmetic generator's `eval` split (a different split
# gives fresh items). Run it in the Halo image on one GPU.
#   bash competition/concise-eval.sh <model-or-adapter-dir> <output-dir> [count=100] [split=eval]
set -euo pipefail
MODEL=${1:?model or adapter dir}
OUT=${2:?output dir}
COUNT=${3:-100}
SPLIT=${4:-eval}
mkdir -p "$OUT"
python scripts/before_training/generate_arithmetic_chains.py --split "$SPLIT" --count "$COUNT" --output "$OUT/items.jsonl"
for SEED in ${SEEDS:-0 1 2}; do
  python scripts/inference/generation/local_sample.py --model "$MODEL" --prompts "$OUT/items.jsonl" \
    --output "$OUT/seed$SEED.jsonl" --temperature 0.6 --seed "$SEED" --max_new_tokens 1024 --batch_size 50 \
    --budgets 256 512 1024 --pad_token '<|endoftext|>' \
    --instruction 'Reasoning: concise. Think only as much as the problem needs.'
done
python - "$OUT" <<'PY'
import json, statistics, sys
out = sys.argv[1]
import glob
runs = [json.load(open(f)) for f in sorted(glob.glob(f"{out}/seed*.jsonl.summary.json"))]
def stat(values):
    return {"mean": statistics.mean(values), "std": statistics.pstdev(values)}
report = {
    "accuracy_by_budget": {b: stat([r["accuracy_by_budget"][b] for r in runs]) for b in runs[0]["accuracy_by_budget"]},
    "mean_tokens": stat([r["mean_tokens"] for r in runs]),
    "unfinished_share": stat([r["unfinished_share"] for r in runs]),
}
json.dump(report, open(f"{out}/report.json", "w"), indent=1)
print(json.dumps(report, indent=1))
PY
