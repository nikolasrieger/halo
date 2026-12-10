"""Analyze saved completions and check prompt overlap without loading a model."""

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import unicodedata
from pathlib import Path


def read_jsonl(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty JSONL: {path}")
    return rows


def wilson(successes, count):
    """Two-sided 95% Wilson interval for a binomial proportion."""
    if count < 1 or not 0 <= successes <= count:
        raise ValueError("Wilson interval requires 0 <= successes <= count and count > 0")
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def read_generations(paths, summary_paths=None):
    if summary_paths is not None and len(summary_paths) != len(paths):
        raise ValueError("Supply one metadata summary per generation file")
    indexed = {}
    for index, path in enumerate(paths):
        summary = Path(summary_paths[index]) if summary_paths else Path(f"{path}.summary.json")
        metadata = json.loads(summary.read_text()) if summary.exists() else {}
        seed = metadata.get("seed")
        for row in read_jsonl(path):
            if not isinstance(row.get("correct"), bool) or not isinstance(row.get("finished"), bool):
                raise ValueError(f"Each completion needs boolean correct and finished: {path}")
            tokens = row.get("num_tokens")
            if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
                raise ValueError(f"Each completion needs positive integer num_tokens: {path}")
            key = (row["id"], row.get("seed", seed))
            if key in indexed:
                raise ValueError(f"Repeated completion key {key}. Supply one completion per item and seed.")
            row["generation_cap"] = metadata.get("max_new_tokens")
            indexed[key] = row
    if not indexed:
        raise ValueError("No generations supplied")
    return indexed


def outcome(row, budget):
    return row["correct"] and row["finished"] and row["num_tokens"] <= budget


def summarize(rows, budgets):
    count = len(rows)
    return {
        "count": count,
        "mean_tokens": statistics.mean(row["num_tokens"] for row in rows),
        "unfinished": sum(not row["finished"] for row in rows),
        "finished_incorrect": sum(row["finished"] and not row["correct"] for row in rows),
        "unfinished_with_correct_box": sum(not row["finished"] and row["correct"] for row in rows),
        "accuracy_by_budget": {
            str(budget): {
                "correct": (correct := sum(outcome(row, budget) for row in rows)),
                "value": correct / count,
                "wilson95": wilson(correct, count),
            }
            for budget in budgets
        },
    }


def paired_analysis(baseline, candidate, budgets, draws=5000, seed=0, group_by=None):
    """Pair identical item/seed keys and bootstrap mean token deltas by item, keeping seeds together."""
    if baseline.keys() != candidate.keys():
        raise ValueError("Baseline and candidate item/seed sets differ; refusing an unpaired comparison")
    if not baseline or draws < 100:
        raise ValueError("Need paired rows and at least 100 bootstrap draws")
    partitions = {}
    item_groups = {}
    if group_by is not None:
        if not group_by.strip():
            raise ValueError("group_by must name a nonempty row field")
        for key, before in baseline.items():
            label = before.get(group_by)
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"Every baseline row needs a nonempty string group field {group_by!r}: {key}")
            if candidate[key].get(group_by) != label:
                raise ValueError(f"Paired group field {group_by!r} differs for {key}")
            if key[0] in item_groups and item_groups[key[0]] != label:
                raise ValueError(f"An item's group field {group_by!r} changes between generation seeds: {key[0]}")
            item_groups[key[0]] = label
            partitions.setdefault(label, []).append(key)
    for row in [*baseline.values(), *candidate.values()]:
        if row.get("generation_cap") is not None and max(budgets) > row["generation_cap"]:
            raise ValueError("An accuracy budget exceeds a recorded generation cap")
    groups = {}
    for key, before in baseline.items():
        after = candidate[key]
        if before.get("prompt") != after.get("prompt") or before.get("answer") != after.get("answer"):
            raise ValueError(f"Paired prompt or answer differs for {key}")
        if not before.get("prompt") or "answer" not in before:
            raise ValueError(f"Missing paired prompt or gold answer for {key}")
        groups.setdefault(key[0], []).append(after["num_tokens"] - before["num_tokens"])
    clusters = list(groups.values())
    rng = random.Random(seed)
    bootstrapped = []
    for _ in range(draws):
        selected = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        bootstrapped.append(sum(sum(group) for group in selected) / sum(map(len, selected)))
    bootstrapped.sort()
    paired = {}
    for budget in budgets:
        counts = {"both_correct": 0, "baseline_only_correct": 0, "candidate_only_correct": 0, "both_fail": 0}
        for key in baseline:
            before, after = outcome(baseline[key], budget), outcome(candidate[key], budget)
            category = (
                "both_correct"
                if before and after
                else "baseline_only_correct"
                if before
                else "candidate_only_correct"
                if after
                else "both_fail"
            )
            counts[category] += 1
        paired[str(budget)] = counts
    seeds = sorted({key[1] for key in baseline}, key=str)
    result = {
        "baseline": summarize(list(baseline.values()), budgets),
        "candidate": summarize(list(candidate.values()), budgets),
        "paired_outcomes": paired,
        "generation_caps": {
            "baseline": sorted({row.get("generation_cap") for row in baseline.values()}, key=str),
            "candidate": sorted({row.get("generation_cap") for row in candidate.values()}, key=str),
        },
        "token_difference": {
            "definition": "candidate minus baseline, all replies including unfinished replies",
            "mean": statistics.mean(value for cluster in clusters for value in cluster),
            "bootstrap95": [bootstrapped[int(0.025 * (draws - 1))], bootstrapped[int(0.975 * (draws - 1))]],
            "draws": draws,
            "seed": seed,
            "resampling_unit": "item ID, retaining all generation seeds",
            "unique_items": len(clusters),
        },
        "per_seed": [
            {
                "seed": generation_seed,
                "baseline": summarize([r for k, r in baseline.items() if k[1] == generation_seed], budgets),
                "candidate": summarize([r for k, r in candidate.items() if k[1] == generation_seed], budgets),
            }
            for generation_seed in seeds
        ],
        "limitations": [
            "Accuracy counts only correct, EOS-terminated replies within each budget.",
            "Token counts include capped replies; finite-cap measurements do not establish unconstrained accuracy "
            "or accuracy equivalence between models.",
            "Wilson intervals describe binomial sampling uncertainty; pooled repeated seeds are correlated.",
            "Bootstrap intervals are conditional on these items and trained checkpoints, not training-run variation.",
            "Token savings do not establish wall-clock, energy or serving-cost savings.",
        ],
    }
    if group_by is not None:
        result["group_by"] = group_by
        result["by_group"] = {
            label: paired_analysis(
                {key: baseline[key] for key in partitions[label]},
                {key: candidate[key] for key in partitions[label]},
                budgets,
                draws,
                seed,
            )
            for label in sorted(partitions)
        }
    return result


def prompt_text(row):
    if isinstance(row.get("prompt"), str):
        return row["prompt"]
    users = [turn["content"] for turn in row.get("messages", []) if turn.get("role") == "user"]
    if users and isinstance(users[0], str):
        return users[0]
    raise ValueError("A row needs prompt text or a string user message")


def normalized_prompt(text):
    """Casefold and collapse punctuation/spacing without removing numbers, names or instructions."""
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def duplicate_check(train_paths, eval_paths):
    """Count eval rows matching training text exactly or after conservative text normalization."""
    training = [prompt_text(row) for path in train_paths for row in read_jsonl(path)]
    evaluation = [prompt_text(row) for path in eval_paths for row in read_jsonl(path)]
    exact = set(training)
    normalized = {normalized_prompt(text) for text in training}
    matches = []
    for index, text in enumerate(evaluation):
        if text in exact or normalized_prompt(text) in normalized:
            matches.append(
                {"eval_row": index, "exact": text in exact, "sha256": hashlib.sha256(text.encode()).hexdigest()}
            )
    return {
        "train_rows": len(training),
        "eval_rows": len(evaluation),
        "matches": matches,
        "exact_matches": sum(match["exact"] for match in matches),
        "normalized_matches": len(matches),
        "limitations": "Checks text identity and conservative normalization only, not semantic near-duplicates. "
        "Instructions remain part of the prompt; use original generator rows for the overlap check.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--baseline-summary", type=Path, nargs="+")
    parser.add_argument("--candidate-summary", type=Path, nargs="+")
    parser.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--train", type=Path, nargs="*")
    parser.add_argument("--eval", type=Path, nargs="*")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--group-by", help="row field for paired subgroup analysis; every row must carry it")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(budget < 1 for budget in args.budgets):
        parser.error("budgets must be positive")
    if bool(args.train) != bool(args.eval):
        parser.error("supply both --train and --eval for an overlap check")
    result = paired_analysis(
        read_generations(args.baseline, args.baseline_summary),
        read_generations(args.candidate, args.candidate_summary),
        args.budgets,
        args.draws,
        args.seed,
        args.group_by,
    )
    result["sources"] = {"baseline": list(map(str, args.baseline)), "candidate": list(map(str, args.candidate))}
    result["sources"]["baseline_summaries"] = list(map(str, args.baseline_summary or []))
    result["sources"]["candidate_summaries"] = list(map(str, args.candidate_summary or []))
    if args.train:
        result["overlap"] = duplicate_check(args.train, args.eval)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
