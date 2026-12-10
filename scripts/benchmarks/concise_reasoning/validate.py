"""Evaluate a frozen question set with one checkpoint and preserve run provenance."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    digest = hashlib.sha256(args.items.read_bytes()).hexdigest()
    metadata = json.loads(args.metadata.read_text())
    if digest != metadata["items_sha256"]:
        raise ValueError("Frozen evaluation items differ from their recorded SHA256")
    if args.output.exists() or Path(f"{args.output}.summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite evaluation outputs: {args.output}")
    command = [
        sys.executable,
        "scripts/inference/generation/local_sample.py",
        "--model",
        args.model,
        "--prompts",
        str(args.items),
        "--output",
        str(args.output),
        "--seed",
        str(args.seed),
        "--temperature",
        "0.6",
        "--top_p",
        "1.0",
        "--max_new_tokens",
        "3072",
        "--batch_size",
        "64",
        "--budgets",
        "256",
        "512",
        "1024",
        "2048",
        "3072",
        "--pad_token",
        "<|endoftext|>",
        "--instruction",
        "Reasoning: concise. Think only as much as the problem needs.",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    result = subprocess.run(command, check=False)
    record = {
        "version": 1,
        "command": command,
        "items_sha256": digest,
        "model": args.model,
        "seed": args.seed,
        "started": start,
        "ended": time.time(),
        "exitCode": result.returncode,
        "limitations": "One generation seed; 3072 tokens remains a finite cap; no general-capability claim.",
    }
    Path(f"{args.output}.run.json").write_text(json.dumps(record, indent=2) + "\n")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
