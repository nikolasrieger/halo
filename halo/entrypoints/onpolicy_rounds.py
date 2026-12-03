"""On-policy self-distillation in rounds, for families no rollout server can update: each round samples from the
previous round's merged policy in this process, keeps verified completions, trains one self-distillation run on
them and merges its adapter into the next round's policy."""

import argparse
import json
import logging
import random
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import yaml

from halo.checkpoint.format import ADAPTER_CONFIG_FILE
from halo.cli import REPO_ROOT, TRAINING_ROOT
from halo.entrypoints.local_generation import read_jsonl, read_prompt_rows, write_jsonl

logger = logging.getLogger(__name__)

SAMPLE_SCRIPT = REPO_ROOT / "scripts" / "inference" / "generation" / "local_sample.py"
TRAIN_SCRIPT = REPO_ROOT / TRAINING_ROOT / "distillation" / "self_distill.py"
MERGE_SCRIPT = REPO_ROOT / "scripts" / "after_training" / "merge_peft_adapters.py"
# Written last in a round's directory: a round holding it is complete and a rerun skips it.
ROUND_DONE_FILE = "round.json"
# One message of a sampled Inkling reply: its thinking or its answer text, each opened by a model-turn header.
_REPLY_MESSAGE = re.compile(r"<\|message_model\|><\|content_(thinking|text)\|>(.*?)<\|end_message\|>", re.DOTALL)


def _run(command: Sequence[str]) -> None:
    logger.info(f"Running: {' '.join(command)}")
    subprocess.run(command, check=True)


def split_reply(text: str) -> tuple[str | None, str]:
    """The reasoning and the answer text of a sampled reply: an Inkling reply is a thinking message and a text message
    behind their turn headers, which the chat template renders from ``reasoning_content`` and ``content``, so each
    goes into its own field and the re-render is the sampled token sequence. A reply with no turn header is all
    answer text. Raises on text that holds a header but is not wholly such messages."""
    if "<|message_model|>" not in text:
        return None, text
    reasoning: list[str] = []
    answer: list[str] = []
    position = 0
    for message in _REPLY_MESSAGE.finditer(text):
        if message.start() != position:
            break
        (reasoning if message.group(1) == "thinking" else answer).append(message.group(2))
        position = message.end()
    if position != len(text):
        raise ValueError(f"Sampled reply is not a sequence of thinking and text messages: {text[position:][:80]!r}")
    return ("".join(reasoning) if reasoning else None), "".join(answer)


def reply_plain_text(text: str) -> str:
    """A sampled reply as plain prose, its turn headers dropped: control tokens in a hint would tokenize as turn
    markers inside the user turn."""
    reasoning, answer = split_reply(text)
    return "\n\n".join(part for part in (reasoning, answer) if part)


def attach_solutions(prompts: Sequence[dict], traces: Sequence[dict], max_solution_tokens: int) -> list[dict]:
    """``prompts`` that have a verified trace of at most ``max_solution_tokens``, each with its shortest finished
    correct trace as ``solution``, the privileged text the teacher branch reads. Prompts with none are dropped: their
    teacher would see no hint, and a longer one would push the teacher branch past the round's ``max_length``."""
    shortest: dict[str, dict] = {}
    for trace in traces:
        if trace.get("correct") and trace.get("finished") and trace["num_tokens"] <= max_solution_tokens:
            best = shortest.get(trace["id"])
            if best is None or trace["num_tokens"] < best["num_tokens"]:
                shortest[trace["id"]] = trace
    kept = [
        {**row, "solution": reply_plain_text(shortest[row["id"]]["text"])} for row in prompts if row["id"] in shortest
    ]
    logger.info(f"{len(kept)} of {len(prompts)} prompts have a verified trace of at most {max_solution_tokens} tokens")
    return kept


def select_round_prompts(rows: Sequence[dict], count: int, seed: int, round_index: int) -> list[dict]:
    """``count`` rows drawn without replacement, a fresh draw per round from one seed."""
    if count >= len(rows):
        return list(rows)
    return random.Random(f"{seed}:{round_index}").sample(list(rows), count)


def build_distill_rows(samples: Sequence[dict], solutions: dict[str, str], keep_per_prompt: int) -> list[dict]:
    """Self-distillation rows from graded samples: per prompt, the ``keep_per_prompt`` shortest completions that
    finished and are correct, each as the conversation it was sampled from plus its reply, with the answer and the
    prompt's privileged solution."""
    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for sample in samples:
        if sample["correct"] and sample["finished"]:
            by_prompt[sample["id"]].append(sample)
    rows = []
    for prompt_id, kept in by_prompt.items():
        for sample in sorted(kept, key=lambda s: s["num_tokens"])[:keep_per_prompt]:
            reasoning, answer = split_reply(sample["text"])
            reply = {"role": "assistant", "content": answer}
            if reasoning is not None:
                reply["reasoning_content"] = reasoning
            rows.append(
                {
                    "id": prompt_id,
                    "messages": [*sample["messages"], reply],
                    "answer": sample["answer"],
                    "solution": solutions[prompt_id],
                }
            )
    return rows


def summarize_samples(samples: Sequence[dict]) -> dict:
    correct = [s["num_tokens"] for s in samples if s["correct"] and s["finished"]]
    return {
        "samples": len(samples),
        "accuracy": len(correct) / len(samples) if samples else 0.0,
        "mean_tokens": sum(s["num_tokens"] for s in samples) / len(samples) if samples else 0.0,
        "mean_tokens_correct": sum(correct) / len(correct) if correct else None,
    }


def build_round_config(
    template: dict, *, policy: str, base_model: str, dataset: Path, output_dir: Path, loop_num_passes: int | None
) -> dict:
    """The round's training config: ``template`` trained from ``policy`` on the round's rows. A reference anchor, when
    the template weighs one, stays on the original base, so rounds do not drift their own anchor; it loads at the
    base's own pass count, as the pass override reaches the policy alone."""
    config = {**template, "model_name_or_path": policy, "dataset": [str(dataset)], "output_dir": str(output_dir)}
    if loop_num_passes is not None:
        config["model_init_kwargs"] = {**(template.get("model_init_kwargs") or {}), "loop_num_passes": loop_num_passes}
    if template.get("reference_kl_coef") and not template.get("reference_model_name_or_path"):
        config["reference_model_name_or_path"] = base_model
    return config


def require_round_adapter(train_dir: Path) -> Path:
    """The adapter of the round's last training checkpoint, the ``checkpoint-N`` with the highest N holding an adapter
    config. Raises when there is none: the round's config must save one, at least at the end."""
    checkpoints = sorted(
        (path for path in train_dir.glob("checkpoint-*") if (path / ADAPTER_CONFIG_FILE).exists()),
        key=lambda path: int(path.name.rsplit("-", 1)[-1]),
    )
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoint-N with an adapter_config.json under {train_dir}. The round's train_config must save its "
            "adapter: set save_strategy to epoch (or steps) with use_peft: true."
        )
    return checkpoints[-1]


def _sample_command(args: argparse.Namespace, policy: str, prompts: Path, output: Path, seed: int) -> list[str]:
    command = [
        sys.executable,
        str(SAMPLE_SCRIPT),
        "--model",
        policy,
        "--prompts",
        str(prompts),
        "--output",
        str(output),
        "--num_samples",
        str(args.samples_per_prompt),
        "--max_new_tokens",
        str(args.max_new_tokens),
        "--temperature",
        str(args.temperature),
        "--top_p",
        str(args.top_p),
        "--batch_size",
        str(args.batch_size),
        "--seed",
        str(seed),
    ]
    for flag, value in (
        ("--pad_token", args.pad_token),
        ("--instruction", args.instruction),
        ("--system", args.system),
        ("--loop_num_passes", args.loop_num_passes),
    ):
        if value is not None:
            command += [flag, str(value)]
    return command


def _train_command(nproc: int, config_path: Path) -> list[str]:
    launcher = [sys.executable] if nproc == 1 else ["torchrun", f"--nproc_per_node={nproc}"]
    return [*launcher, str(TRAIN_SCRIPT), str(config_path)]


def run_rounds(args: argparse.Namespace, run_command: Callable[[Sequence[str]], None] = _run) -> list[dict]:
    """Run ``args.rounds`` rounds under ``args.output_dir``, skipping rounds already complete, and return each round's
    record. Raises when a round keeps no verified completion, as training on nothing would end the run silently."""
    template = yaml.safe_load(args.train_config.read_text())
    prompts = read_prompt_rows(args.prompts)
    unanswered = [row["id"] for row in prompts if "answer" not in row]
    if unanswered:
        raise ValueError(
            f"{len(unanswered)} rows of {args.prompts} have no 'answer' to verify against, e.g. {unanswered[0]}"
        )
    rows = attach_solutions(prompts, read_jsonl(args.traces), args.max_solution_tokens)
    if not rows:
        raise ValueError(f"No prompt in {args.prompts} has a short enough correct finished trace in {args.traces}")
    solutions = {row["id"]: row["solution"] for row in rows}
    records = []
    policy = args.base_model
    for round_index in range(1, args.rounds + 1):
        round_dir = args.output_dir / f"round_{round_index}"
        merged = round_dir / "merged"
        done = round_dir / ROUND_DONE_FILE
        if done.exists():
            records.append(json.loads(done.read_text()))
            policy = str(merged)
            continue
        prompts_path = round_dir / "prompts.jsonl"
        prompt_rows = select_round_prompts(rows, args.prompts_per_round, args.seed, round_index)
        write_jsonl(prompts_path, [{key: row[key] for key in ("id", "prompt", "answer")} for row in prompt_rows])
        samples_path = round_dir / "samples.jsonl"
        run_command(_sample_command(args, policy, prompts_path, samples_path, args.seed + round_index))
        samples = read_jsonl(samples_path)
        distill_rows = build_distill_rows(samples, solutions, args.keep_per_prompt)
        if not distill_rows:
            raise ValueError(f"Round {round_index} kept no correct finished completion out of {len(samples)}")
        dataset = round_dir / "distill.jsonl"
        write_jsonl(dataset, distill_rows)
        train_dir = round_dir / "train"
        config_path = round_dir / "train.yaml"
        config = build_round_config(
            template,
            policy=policy,
            base_model=args.base_model,
            dataset=dataset,
            output_dir=train_dir,
            loop_num_passes=args.loop_num_passes,
        )
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        run_command(_train_command(args.nproc, config_path))
        adapter = require_round_adapter(train_dir)
        run_command([sys.executable, str(MERGE_SCRIPT), "--adapter_dir", str(adapter), "--output_dir", str(merged)])
        record = {
            "round": round_index,
            "policy": policy,
            "distill_rows": len(distill_rows),
            **summarize_samples(samples),
        }
        done.write_text(json.dumps(record, indent=2) + "\n")
        logger.info(f"Round {round_index}: {json.dumps(record)}")
        records.append(record)
        policy = str(merged)
    return records


def add_onpolicy_rounds_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--base_model", required=True)
    parser.add_argument(
        "--train_config",
        type=Path,
        required=True,
        help="self-distillation YAML; the driver sets its model, dataset and output_dir per round",
    )
    parser.add_argument("--prompts", type=Path, required=True, help="JSONL with id, prompt and answer")
    parser.add_argument(
        "--traces",
        type=Path,
        required=True,
        help="local_sample.py output on the base model; a prompt's shortest correct trace is its privileged solution",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--max_solution_tokens",
        type=int,
        default=3072,
        help="longest trace a prompt may take as its solution; keep it, the prompt, the hint and max_new_tokens "
        "within the train_config's max_length",
    )
    parser.add_argument("--pad_token", default=None, help="the pad token for sampling, for a tokenizer naming none")
    parser.add_argument("--prompts_per_round", type=int, default=1000)
    parser.add_argument("--samples_per_prompt", type=int, default=4)
    parser.add_argument("--keep_per_prompt", type=int, default=2)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--instruction", default=None, help="text appended to every prompt the student sees")
    parser.add_argument("--system", default=None)
    parser.add_argument(
        "--loop_num_passes",
        type=int,
        default=None,
        help="a looped model's pass count, for sampling and training alike",
    )
    parser.add_argument("--nproc", type=int, default=1, help="training processes; 1 runs python, more torchrun")
    parser.add_argument("--seed", type=int, default=0)
    return parser
