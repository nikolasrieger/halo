#!/usr/bin/env python
"""Write multi-step arithmetic word problems with exact integer answers, as RLVR prompt JSONL.

    halo run before-training/generate-arithmetic-chains --split train --count 4000 --output data/chains/train.jsonl

Each problem is a chain of ``--min-steps`` to ``--max-steps`` operations on one running quantity, rendered from
templates and solved in Python, so an answer never comes from a model. A row's random stream is keyed by its split,
the seed and its index: the same arguments write the same rows, and another split name (``eval``, ``fresh``) draws
problems training never saw. Rows carry ``id``, ``prompt``, ``answer`` (a string, as ``accuracy_reward`` reads it)
and ``steps``."""

import argparse
import json
import random
from pathlib import Path

NAMES = (
    "Ada",
    "Bruno",
    "Chiara",
    "Dmitri",
    "Elif",
    "Farah",
    "Goran",
    "Hana",
    "Ines",
    "Jonas",
    "Kofi",
    "Lena",
    "Mateo",
    "Nadia",
    "Omar",
    "Priya",
    "Quentin",
    "Rosa",
    "Sven",
    "Tariq",
    "Uma",
    "Viktor",
    "Wen",
    "Yara",
    "Zoltan",
)
ITEMS = (
    "apples",
    "stamps",
    "marbles",
    "books",
    "bolts",
    "seedlings",
    "postcards",
    "batteries",
    "jars of honey",
    "trading cards",
    "tiles",
    "candles",
    "spools of thread",
    "bags of rice",
    "notebooks",
)
ANSWER_INSTRUCTION = "Put the final answer, a single integer, in \\boxed{}."


def _add(rng: random.Random, q: int, who: str, other: str, item: str) -> tuple[str, int]:
    b = rng.randint(3, 120)
    text = rng.choice(
        (f"{who} then gets {b} more {item}.", f"A delivery adds {b} {item}.", f"{who} receives {b} more {item}.")
    )
    return text, q + b


def _subtract(rng: random.Random, q: int, who: str, other: str, item: str) -> tuple[str, int] | None:
    if q < 4:
        return None
    b = rng.randint(1, q - 1)
    text = rng.choice((f"{who} gives away {b} {item}.", f"{b} {item} are lost.", f"{who} uses up {b} {item}."))
    return text, q - b


def _multiply(rng: random.Random, q: int, who: str, other: str, item: str) -> tuple[str, int] | None:
    if q > 2000:
        return None
    k = rng.randint(2, 5)
    text = rng.choice(
        (
            f"{who} buys {k - 1} times as many {item} as {who} has right now and adds them.",
            f"The number of {item} {who} has grows to {k} times what it was.",
        )
    )
    return text, q * k


def _divide(rng: random.Random, q: int, who: str, other: str, item: str) -> tuple[str, int] | None:
    divisors = [k for k in range(2, 10) if q % k == 0 and q // k >= 2]
    if not divisors:
        return None
    k = rng.choice(divisors)
    text = rng.choice(
        (
            f"{who} splits the {item} equally into {k} boxes and keeps only one box.",
            f"{who} shares the {item} equally among {k} people, {who} included, and keeps one share.",
        )
    )
    return text, q // k


def _percent(rng: random.Random, q: int, who: str, other: str, item: str) -> tuple[str, int] | None:
    percents = [p for p in (10, 20, 25, 40, 50, 60, 75, 80) if q * p % 100 == 0 and q * p // 100 < q]
    if not percents:
        return None
    p = rng.choice(percents)
    return f"{who} sells {p}% of the {item}.", q - q * p // 100


def _compare(rng: random.Random, q: int, who: str, other: str, item: str) -> tuple[str, int] | None:
    if q > 2000:
        return None
    k = rng.randint(2, 3)
    b = rng.randint(1, 30)
    text = f"A delivery gives {who} {b} more than {k} times as many {item} as {who} has at that moment."
    return text, q + k * q + b


OPERATIONS = (_add, _subtract, _multiply, _divide, _percent, _compare)


def build_problem(rng: random.Random, steps: int) -> tuple[str, int]:
    """One problem of ``steps`` operations after the opening amount: its text and its answer."""
    who, other = rng.sample(NAMES, 2)
    item = rng.choice(ITEMS)
    q = rng.randint(5, 90)
    sentences = [f"{who} has {q} {item}."]
    while len(sentences) <= steps:
        result = rng.choice(OPERATIONS)(rng, q, who, other, item)
        if result is None:
            continue
        text, q = result
        sentences.append(text)
    price = rng.randint(2, 15)
    if rng.random() < 0.3:
        question = f"Each of the {item} is worth {price} dollars. What are {who}'s {item} worth in total, in dollars?"
        q *= price
    else:
        question = f"How many {item} does {who} have now?"
    return " ".join(sentences) + " " + question, q


def build_rows(split: str, seed: int, count: int, min_steps: int, max_steps: int) -> list[dict]:
    rows = []
    for index in range(count):
        rng = random.Random(f"{split}:{seed}:{index}")
        steps = rng.randint(min_steps, max_steps)
        text, answer = build_problem(rng, steps)
        rows.append(
            {
                "id": f"{split}-{seed}-{index}",
                "prompt": f"{text}\n\n{ANSWER_INSTRUCTION}",
                "answer": str(answer),
                "steps": steps,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, help="names the random stream: train, eval, fresh, ...")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.min_steps <= args.max_steps:
        parser.error("need 1 <= --min-steps <= --max-steps")
    rows = build_rows(args.split, args.seed, args.count, args.min_steps, args.max_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
