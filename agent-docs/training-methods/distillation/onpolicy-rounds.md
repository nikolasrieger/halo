# On-Policy Rounds

[Online SDPG](online-sdpg.md) needs a rollout server that takes the policy's weights or adapters, and some families have none ([Which families each engine serves](../../infrastructure/rollout-servers.md#which-families-each-engine-serves)): Inkling-2-Mini, Zaya, Mistral4 and DeepSeek-V4 among them. The rounds driver gets the same on-policy signal one round at a time. Each round samples from the current policy inside the process, keeps the completions a verifier accepts, trains one [self-distillation](self-distillation.md) run on them and merges the adapter into the next round's policy.

Driver `run_rounds` (`halo/entrypoints/onpolicy_rounds.py`), script `scripts/inference/generation/onpolicy_rounds.py`. Launch it with `python`: it starts the sampling, training and merge processes itself, training under `torchrun` when `nproc` > 1.

## One round

1. **Sample.** `scripts/inference/generation/local_sample.py` loads the policy (the base in round 1, `round_{k-1}/merged` after it) under the family patches training applies and draws `samples_per_prompt` completions for `prompts_per_round` prompts, a fresh draw per round. `instruction` is appended to each prompt, so the student's mode is part of what it trains on.
2. **Verify.** A completion is kept only if it ended on a stop token within `max_new_tokens` and the selected verifier accepts it. The default, `--verifier boxed`, compares the last `\boxed{}` with the row's answer. `--verifier json` compares the final response with the row's JSON answer object, requiring identical keys and value types and rejecting duplicate keys. Generate the initial traces with the same verifier. Per prompt the `keep_per_prompt` shortest survive.
3. **Train.** The kept rows go to `self_distill.py` through `round_k/distill.jsonl` as `messages` (the sampled conversation plus the completion), `answer` and `solution`. `solution` is the prompt's shortest verified trace from `traces`, a `local_sample.py` run on the base, of at most `max_solution_tokens`: the teacher branch reads it through `sdpg_hint_template`, and `self_distill.py` raises on a branch over `max_length`, so the cap, the prompt, the hint and `max_new_tokens` must fit in it. The driver sets `model_name_or_path`, `dataset` and `output_dir` of `train_config` per round and, when the config weighs `reference_kl_coef`, keeps the anchor on the original base.
4. **Merge.** The highest `checkpoint-N` adapter of the round merges through `merge_peft_adapters.py` into `round_k/merged`, so `train_config` must save one (`save_strategy: epoch`).

`round_k/round.json`, written last, records the round's sampled accuracy, token counts and kept rows; a rerun skips every round holding it. A round that keeps no completion raises.

## What it is and is not

The samples of a round come from the policy that round trains, so the first step of each round is on-policy and later steps drift by one round's updates. `self_distill.py` always adds `L_sft` on the kept rows, so a round is also rejection-sampling fine-tuning on verified samples.

`loop_num_passes` samples and trains a looped model (Inkling-2-Mini) at another pass count: `local_sample.py --loop_num_passes` and `model_init_kwargs` in the round's training config. The reference anchor takes no override and runs at the release's pass count, so a run at fewer passes is anchored to the full-depth base.

The sampler decodes a completion with its special tokens and without its stop token, and training re-renders it through the chat template, so a template that rewrites an assistant turn (a reasoning field it renders apart) trains on tokens other than the sampled ones. A tokenizer with no pad token (Inkling 2's) needs `pad_token`.

Example: [`examples/distillation/inkling2/concise-reasoning-rounds.sh`](../../../examples/distillation/inkling2/concise-reasoning-rounds.sh), with its round config [`self-distill-inkling2-mini-concise.yaml`](../../../examples/distillation/inkling2/self-distill-inkling2-mini-concise.yaml). Each round writes a merged bf16 model, about 53 GB for Inkling-2-Mini: put `output_dir` on a large scratch volume.

Tests: `pytest -m cpu tests/cpu/inference/test_onpolicy_rounds.py tests/cpu/inference/test_local_sampling.py`.

## Related pages

- [Self-Distillation](self-distillation.md) · [Online SDPG](online-sdpg.md) · [Distillation Overview](README.md)
