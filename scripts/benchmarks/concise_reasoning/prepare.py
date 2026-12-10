"""Freeze a 64-item arithmetic validation set before evaluating a checkpoint.

Uses 32 new chain instances, 16 GSM8K test questions and 16 operational arithmetic questions.
The output records source hashes and deterministic selection, with no model-dependent filtering.
"""

import argparse
import hashlib
import json
import random
import re
import runpy
import urllib.request
from pathlib import Path

GSM8K_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM8K_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
GSM8K_URL = (
    f"https://raw.githubusercontent.com/openai/grade-school-math/{GSM8K_REVISION}/grade_school_math/data/test.jsonl"
)
SPLIT = "validation-2026-12-04"
SEED = 42
ANSWER_INSTRUCTION = "Put the final answer, a single integer, in \\boxed{}."


def build_transfer_rows() -> list[dict]:
    """Sixteen operational questions with integer answers computed from their stated inputs."""
    rng = random.Random(f"{SPLIT}:{SEED}:transfer")
    rows = []
    for _ in range(4):
        quantity = rng.randrange(20, 101, 20)
        price = rng.randrange(20, 201, 20)
        discount = rng.choice((10, 20, 25))
        shipping = rng.randrange(100, 501, 50)
        credit = rng.randrange(50, 251, 25)
        gross = quantity * price
        assert gross * discount % 100 == 0
        answer = gross - gross * discount // 100 + shipping - credit
        rows.append(
            {
                "prompt": (
                    "Invoice calculation. All amounts below are integer cents.\n"
                    f"Quantity: {quantity}\nUnit price: {price}\nMerchandise discount: {discount}%\n"
                    f"Shipping: {shipping}\nPrepaid credit: {credit}\n"
                    "Apply the discount only to the merchandise subtotal, then add shipping and subtract the "
                    "credit. There are no taxes or other charges. How many cents remain payable?"
                ),
                "answer": str(answer),
                "provenance": {
                    "family": "invoice",
                    "inputs": [quantity, price, discount, shipping, credit],
                    "formula": "quantity * price * (100 - discount) // 100 + shipping - credit",
                },
            }
        )
        stock = rng.randint(40, 120)
        reserved = rng.randint(20, 35)
        demand = rng.randint(140, 240)
        pack = rng.choice((6, 8, 12, 20))
        missing = max(0, demand - (stock - reserved))
        answer = (missing + pack - 1) // pack
        rows.append(
            {
                "prompt": (
                    "Purchase-order planning.\n"
                    f"Units physically in stock: {stock}\nUnits reserved for an older order: {reserved}\n"
                    f"Units required by a new order: {demand}\nSupplier pack size: {pack}\n"
                    "Reserved units cannot fill the new order. The supplier sells only whole packs. "
                    "What is the minimum number of packs to buy to fill the new order completely?"
                ),
                "answer": str(answer),
                "provenance": {
                    "family": "whole_pack_order",
                    "inputs": [stock, reserved, demand, pack],
                    "formula": "ceil(max(0, demand - (stock - reserved)) / pack)",
                },
            }
        )
        opening, received = rng.randint(100, 300), rng.randint(20, 90)
        shipped, returned, damaged = rng.randint(20, 80), rng.randint(2, 15), rng.randint(1, 10)
        distractor = rng.randint(50, 200)
        answer = opening + received - shipped + returned - damaged
        rows.append(
            {
                "prompt": (
                    "Reconcile this warehouse ledger. Opening rows set the initial count; receipts and customer "
                    "returns increase it; shipments and damage write-offs decrease it. "
                    "Each row is a separate transaction.\n"
                    "sku,event,units\n"
                    f"A,opening,{opening}\nB,opening,{distractor}\nA,receipt,{received}\n"
                    f"A,shipment,{shipped}\nB,shipment,17\nA,customer_return,{returned}\n"
                    f"A,damage_writeoff,{damaged}\n"
                    "How many usable units of SKU A remain?"
                ),
                "answer": str(answer),
                "provenance": {
                    "family": "warehouse_ledger",
                    "inputs": [opening, received, shipped, returned, damaged, distractor],
                    "formula": "opening + received - shipped + returned - damaged",
                },
            }
        )
        lines, hourly_rate, hours = rng.randint(2, 5), rng.randrange(20, 81, 20), rng.randint(4, 9)
        rejected_percent = rng.choice((5, 10, 15))
        committed = rng.randint(20, 100)
        production = lines * hourly_rate * hours
        assert production * rejected_percent % 100 == 0
        answer = production - production * rejected_percent // 100 - committed
        rows.append(
            {
                "prompt": (
                    "Shift allocation.\n"
                    f"Production lines: {lines}\nOutput per line per hour: {hourly_rate} units\n"
                    f"Hours worked by every line: {hours}\nRejected output: exactly {rejected_percent}%\n"
                    f"Accepted units already committed to customers: {committed}\n"
                    "All lines work simultaneously at the stated rate. Rejected units cannot be sold. "
                    "How many accepted, uncommitted units remain after the shift?"
                ),
                "answer": str(answer),
                "provenance": {
                    "family": "shift_allocation",
                    "inputs": [lines, hourly_rate, hours, rejected_percent, committed],
                    "formula": "lines * hourly_rate * hours * (100 - rejected_percent) // 100 - committed",
                },
            }
        )
    for index, row in enumerate(rows):
        row.update(id=f"transfer-{SEED}-{index}", suite="operational_transfer")
        row["prompt"] += f"\n\n{ANSWER_INSTRUCTION}"
        row["provenance"].update(source="programmatic operational arithmetic", seed=SEED, index=index)
    return rows


def build_validation_rows(gsm8k_bytes: bytes, generator_path: Path) -> tuple[list[dict], dict]:
    """Validate the pinned source and return fixed rows and their selection provenance."""
    digest = hashlib.sha256(gsm8k_bytes).hexdigest()
    if digest != GSM8K_SHA256:
        raise ValueError(f"GSM8K source hash {digest} differs from pinned {GSM8K_SHA256}")
    generator = runpy.run_path(str(generator_path))
    rows = generator["build_rows"](SPLIT, SEED, 32, 4, 10)
    for row in rows:
        row.update(
            suite="arithmetic_chains",
            provenance={"source": "generate_arithmetic_chains.py", "split": SPLIT, "seed": SEED},
        )
    gsm8k = [json.loads(line) for line in gsm8k_bytes.splitlines() if line.strip()]
    indices = sorted(random.Random(SEED).sample(range(len(gsm8k)), 16))
    for index in indices:
        source = gsm8k[index]
        answer = source["answer"].rsplit("####", 1)[-1].strip().replace(",", "")
        if not re.fullmatch(r"-?\d+", answer):
            raise ValueError(f"GSM8K item {index} has a noninteger answer: {answer!r}")
        rows.append(
            {
                "id": f"gsm8k-test-{index}",
                "prompt": f"{source['question']}\n\n{ANSWER_INSTRUCTION}",
                "answer": answer,
                "suite": "gsm8k_test",
                "provenance": {"source": GSM8K_URL, "revision": GSM8K_REVISION, "index": index},
            }
        )
    rows.extend(build_transfer_rows())
    if len(rows) != 64 or len({row["id"] for row in rows}) != 64:
        raise ValueError("Validation must contain exactly 64 uniquely identified items")
    return rows, {
        "version": 1,
        "split": SPLIT,
        "seed": SEED,
        "counts": {"arithmetic_chains": 32, "gsm8k_test": 16, "operational_transfer": 16},
        "gsm8k": {
            "url": GSM8K_URL,
            "revision": GSM8K_REVISION,
            "sha256": digest,
            "indices": indices,
            "selection": "sorted(random.Random(42).sample(range(1319), 16))",
        },
        "chain_generator_sha256": hashlib.sha256(generator_path.read_bytes()).hexdigest(),
        "prepare_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limitations": [
            "Arithmetic-chain items share the training generator's template families.",
            "GSM8K may have appeared in the base model's pretraining data; that overlap is unknown.",
            "Operational transfer covers four arithmetic formats and is not a general capability test.",
            "Sixteen-item transfer subsets have substantial sampling uncertainty.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gsm8k-source", type=Path, help="optional local copy; its pinned hash is always checked")
    args = parser.parse_args()
    if args.gsm8k_source:
        source = args.gsm8k_source.read_bytes()
    else:
        with urllib.request.urlopen(GSM8K_URL, timeout=60) as response:
            source = response.read()
    generator = Path(__file__).resolve().parents[3] / "scripts/before_training/generate_arithmetic_chains.py"
    rows, metadata = build_validation_rows(source, generator)
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()
    metadata["items_sha256"] = hashlib.sha256(payload).hexdigest()
    metadata_payload = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"items.jsonl": payload, "metadata.json": metadata_payload}
    for name, content in outputs.items():
        path = args.output_dir / name
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Refusing to replace a different frozen file: {path}")
    for name, content in outputs.items():
        (args.output_dir / name).write_bytes(content)
    print(json.dumps({"items": 64, "sha256": metadata["items_sha256"], "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
