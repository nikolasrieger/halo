"""Run the matched round-two controls or compare repair with one additional draw."""

import argparse
import json
from pathlib import Path

import yaml

from halo.entrypoints.onpolicy_rounds import require_round_adapter
from scripts.benchmarks.structured_extraction.run import run_checkout_script

MOUNT = Path("/mnt/halo")
ROUND1 = MOUNT / "final/rounds/round_1/merged"
ROUND2 = MOUNT / "final/rounds2/round_1"
EVAL = Path("competition/artifacts/concise-reasoning/confirmation/items.jsonl")
AUDIT = Path("competition/artifacts/concise-reasoning/audit/audit.json")
INSTRUCTION = "Reasoning: concise. Think only as much as the problem needs."


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sample(model, prompts, output, cap, seed, instruction, batch):
    run_checkout_script(
        "scripts/inference/generation/local_sample.py", "--model", str(model),
        "--prompts", str(prompts), "--output", str(output), "--seed", str(seed),
        "--temperature", "0.6", "--top_p", "1.0", "--max_new_tokens", str(cap),
        "--batch_size", str(batch), "--pad_token", "<|endoftext|>", "--instruction", instruction,
        "--budgets", "256", "512", "1024", "2048", "3072",
    )


def control(arm, output, checkpoint=None):
    if checkpoint is not None:
        prompt = json.loads((MOUNT / "inkling-followups-v1/prompt-selection.json").read_text())["prompt"]
        sample(checkpoint, EVAL, output / "eval.jsonl", 3072, 0, prompt, 64)
        return
    config = yaml.safe_load((ROUND2 / "train.yaml").read_text())
    if config["model_name_or_path"] != str(ROUND1) or config["dataset"] != [str(ROUND2 / "distill.jsonl")]:
        raise ValueError("Saved round-two recipe does not match the intended control")
    config.pop("sdpg_hint_template", None)
    config.update(sdpg_beta_base=0, output_dir=str(output / "train"), report_to="none")
    if arm == "supervised":
        config["reference_kl_coef"] = 0
        config.pop("reference_model_name_or_path", None)
    settings = output / "train.yaml"
    settings.write_text(yaml.safe_dump(config, sort_keys=False))
    run_checkout_script("scripts/training/distillation/self_distill.py", str(settings))
    adapter = require_round_adapter(output / "train")
    prompt = json.loads((MOUNT / "inkling-followups-v1/prompt-selection.json").read_text())["prompt"]
    sample(adapter, EVAL, output / "eval.jsonl", 3072, 0, prompt, 64)


def repair(output):
    audit = json.loads(AUDIT.read_text())
    allowed = {r["id"] for r in audit["training"]["train.jsonl"]["items"] if r["status"] != "contradiction"}
    references = {r["id"]: r for r in read(ROUND2 / "distill.jsonl")}
    failures = {}
    for row in read(ROUND2 / "samples.jsonl"):
        if row["id"] in allowed and row["id"] in references and not (row["finished"] and row["correct"]):
            failures.setdefault(row["id"], row)
    ids = sorted(failures)[:16]
    if len(ids) < 4:
        raise ValueError(f"Only {len(ids)} eligible training-side failures")
    for arm in ("redraw", "repair"):
        rows = []
        for i in ids:
            failed = failures[i]
            prompt = failed["prompt"]
            if arm == "repair":
                prompt += "\n\nRecheck and repair this earlier attempt.\nAttempt:\n"
                prompt += failed["text"].replace("<|", "[").replace("|>", "]")
                prompt += "\nVerified solution:\n" + references[i]["solution"].replace("<|", "[").replace("|>", "]")
                prompt += "\nReturn the final corrected answer in a box."
            rows.append({"id": i, "prompt": prompt, "answer": failed["answer"]})
        prompts = output / f"{arm}-prompts.jsonl"
        prompts.write_text("".join(json.dumps(row) + "\n" for row in rows))
        sample(ROUND1, prompts, output / f"{arm}.jsonl", 512, 23, INSTRUCTION, 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("supervised", "reference_kl", "repair"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.arm == "repair":
        repair(args.output)
    else:
        control(args.arm, args.output, args.checkpoint)


if __name__ == "__main__":
    main()
