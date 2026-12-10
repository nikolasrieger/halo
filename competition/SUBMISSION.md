# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @nikolasrieger
- Branch of the public fork that holds the final code: work

## What changed and why

The experiment trains concise arithmetic reasoning through two rounds of shortest-correct response selection
and Halo self-distillation. An attention LoRA learns from verified responses, with a privileged solution on the
teacher branch. A frozen evaluation compares the base and trained models on arithmetic chains, GSM8K and
operational arithmetic formats. Modal runs the sampling, training, merges and evaluation on H200 GPUs.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Share of completions with the exact boxed answer, EOS-terminated within 3072 tokens, on the frozen set
(32 arithmetic chains, 16 GSM8K, 16 operational questions). Inkling-2-Mini base 0.8542, round-2 model 0.974.
One H200, temperature 0.6, 64 completions per seed, mean of sampling seeds 0, 1 and 2; every run exited with code 0.

- Within 256 tokens: 0.1458 to 0.5885
- Within 512 tokens: 0.5 to 0.8385
- Within 1024 tokens: 0.6979 to 0.9479
- Within 2048 tokens: 0.8333 to 0.9688
- Mean tokens per reply: 935.64 to 315.94
- Unfinished share: 0.12 to 0.0

## How to reproduce

```bash
python scripts/benchmarks/concise_reasoning/validate.py \
  --model <model-or-merged-checkpoint> \
  --items competition/artifacts/concise-reasoning/frozen/items.jsonl \
  --metadata competition/artifacts/concise-reasoning/frozen/metadata.json \
  --output <absolute-output-path>/seed0.jsonl --seed 0
```

One H200, about 27 minutes for one seed of base and candidate together. The round-2 checkpoint is not public yet.

## What it builds on

Halo's self-distillation trainer. GSM8K test questions (OpenAI grade-school-math, MIT) serve for evaluation only.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

Each measurement is 64 completions per seed over 3 seeds. General-capability retention, a supervised-only
ablation and clean-clone reproduction are untested. Token savings do not establish matching latency gains.
See [the experiment guide](CONCISE_REASONING.md) for provenance and the remaining checks.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @nikolasrieger, 2026-12-01
