"""Train and evaluate two Inkling adapters on the same verified extraction rows."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from halo.entrypoints.local_generation import read_jsonl, write_jsonl
from halo.entrypoints.onpolicy_rounds import build_distill_rows, require_round_adapter

BASE = "thinkingmachines/Inkling-2-Mini"
DATA = Path("competition/artifacts/structured-extraction")
RECIPE = Path("examples/distillation/inkling2/self-distill-inkling2-mini-concise.yaml")


def run_checkout_script(script, *args):
    bootstrap = "import runpy,sys; sys.path.insert(0, '/workspace'); sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
    subprocess.run([sys.executable, "-c", bootstrap, script, *args], check=True)


def sample(model, prompts, output, samples, seed=0):
    run_checkout_script(
            "scripts/inference/generation/local_sample.py",
            "--model", str(model), "--prompts", str(prompts), "--output", str(output),
            "--verifier", "json", "--num_samples", str(samples), "--seed", str(seed),
            "--temperature", "0.6", "--top_p", "1.0", "--max_new_tokens", "768",
            "--budgets", "128", "256", "512", "768", "--batch_size", "24",
            "--pad_token", "<|endoftext|>",
    )


def train(output, dataset, beta):
    config = yaml.safe_load(RECIPE.read_text())
    config.update(
        dataset=[str(dataset)], output_dir=str(output), reference_kl_coef=0, sdpg_beta_base=beta,
        gradient_accumulation_steps=4, learning_rate=1e-4, max_length=2048, report_to="none",
    )
    if beta:
        config["sdpg_hint_template"] = "\n\nVerified extraction for the teacher: {solution}"
    else:
        config.pop("sdpg_hint_template", None)
    settings = output.parent / f"{output.name}.yaml"
    settings.write_text(yaml.safe_dump(config, sort_keys=False))
    run_checkout_script("scripts/training/distillation/self_distill.py", str(settings))
    return require_round_adapter(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse-results", type=Path)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    plan = json.loads((DATA / "plan.json").read_text())
    for split in ("train", "test"):
        payload = (DATA / f"{split}.jsonl").read_bytes()
        if hashlib.sha256(payload).hexdigest() != plan[split]["sha256"]:
            raise ValueError(f"Frozen {split} data hash mismatch")
    source = DATA / "train.jsonl"
    samples = output / "train-samples.jsonl"
    if args.reuse_results:
        for name in ("train-samples.jsonl", "train-samples.jsonl.summary.json", "base.jsonl", "base.jsonl.summary.json"):
            shutil.copy2(args.reuse_results / name, output / name)
    else:
        sample(BASE, source, samples, 2)
    references = {row["id"]: json.dumps(row["answer"], sort_keys=True) for row in read_jsonl(source)}
    selected = build_distill_rows(read_jsonl(samples), references, keep_per_prompt=1)
    if len(selected) < 48:
        raise RuntimeError(f"Only {len(selected)} of {len(references)} training prompts passed verification")
    dataset = output / "selected.jsonl"
    write_jsonl(dataset, selected)
    test = DATA / "test.jsonl"
    if not args.reuse_results:
        sample(BASE, test, output / "base.jsonl", 1)
    for name, beta in (("supervised", 0.0), ("distilled", 1.0)):
        adapter = train(output / name, dataset, beta)
        sample(adapter, test, output / f"{name}.jsonl", 1)


if __name__ == "__main__":
    main()
