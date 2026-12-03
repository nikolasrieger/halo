"""CPU check: unit tests + the real self-distill collator on step-2's saved rows, old vs rebuilt."""

import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper"
ROUND = "/mnt/halo/step2/rounds/round_1"

CHECK = r'''
import json, sys
from pathlib import Path
import yaml
from halo.entrypoints.local_generation import read_jsonl
from halo.entrypoints.onpolicy_rounds import attach_solutions, build_distill_rows, split_reply
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
from halo.data.collators.self_distill import encode_self_distill_row
from scripts.benchmarks.reference.labelled_data import build_self_distill_collator

MODEL = "thinkingmachines/Inkling-2-Mini"
cfg = yaml.safe_load(Path("examples/distillation/inkling2/self-distill-inkling2-mini-concise.yaml").read_text())
tok = resolve_tokenizer(load_processing_class(MODEL))
tok.pad_token = cfg["pad_token"]
collator = build_self_distill_collator(cfg, tok, MODEL)
print("collator builds teacher branch:", collator.builds_teacher_branch)

def run(name, rows):
    ok = bad = 0
    first_error = None
    for row in rows:
        try:
            encode_self_distill_row(row, collator)
            ok += 1
        except ValueError as exc:
            bad += 1
            first_error = first_error or str(exc)[:200]
    print(f"[{name}] rows={len(rows)} encoded_ok={ok} failed={bad}")
    if first_error:
        print(f"[{name}] first error: {first_error}")
    return ok, bad

old = read_jsonl(Path("/mnt/halo/step2/rounds/round_1/distill.jsonl"))
run("old rows", old)

samples = read_jsonl(Path("/mnt/halo/step2/rounds/round_1/samples.jsonl"))
finished = [s for s in samples if s["finished"]]
for s in finished:
    split_reply(s["text"])
print("split_reply parsed all", len(finished), "finished samples")
prompts = read_jsonl(Path("/mnt/halo/step2/train.jsonl"))
traces = read_jsonl(Path("/mnt/halo/step2/train-traces.jsonl"))
solved = attach_solutions(prompts, traces, 2048)
solutions = {r["id"]: r["solution"] for r in solved}
used = [s for s in samples if s["id"] in solutions]
new = build_distill_rows(used, solutions, 2)
ok, bad = run("rebuilt rows", new)

row = new[0]
enc = encode_self_distill_row(row, collator)
raw = next(s["text"] for s in used if s["id"] == row["id"] and row["messages"][-1]["content"] in s["text"])
student = tok.decode(enc["input_ids"], skip_special_tokens=False)
print("student render contains the sampled text verbatim:", raw in student)
trained = [i for i, l in zip(enc["input_ids"], enc["labels"]) if l != -100]
print("trained tokens (student/teacher):", sum(l != -100 for l in enc["labels"]), sum(l != -100 for l in enc["teacher_labels"]))
print("trained tail:", repr(tok.decode(trained[-30:], skip_special_tokens=False)))
print("hint in teacher render has control tokens:", "[Reference solution" in tok.decode(enc["teacher_input_ids"], skip_special_tokens=False))
sys.exit(1 if bad else 0)
'''

app = modal.App("halo-inkling2-check")
image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets"})
    .add_local_dir(REPO, "/workspace", ignore=[".git", "info", "**/__pycache__", "data", "checkpoints", ".env", "modal_out"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=1200)
def run() -> int:
    tests = subprocess.run(
        ["python", "-m", "pytest", "-q", "-m", "cpu", "tests/cpu/inference/test_onpolicy_rounds.py"],
        cwd="/workspace",
        capture_output=True,
        text=True,
    )
    print("PYTEST:", *tests.stdout.strip().splitlines()[-6:], sep="\n")
    check = subprocess.run(["python", "-c", CHECK], cwd="/workspace")
    return tests.returncode or check.returncode


@app.local_entrypoint()
def main() -> None:
    rc = run.remote()
    print("EXIT", rc)
    if rc:
        raise SystemExit(rc)
