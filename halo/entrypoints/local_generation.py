"""Sampling and graded evaluation of a model or adapter loaded in this process, for families no rollout server takes:
prompt JSONL in, one JSONL row per completion out, and per-budget accuracy when the prompts carry an ``answer``."""

import argparse
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch
from peft import PeftConfig
from transformers import AutoConfig

from halo.checkpoint.format import ADAPTER_CONFIG_FILE
from halo.checkpoint.tools.bf16_conversion import load_model
from halo.data.turn_markers import resolve_eos_token_ids
from halo.inference.local_sampling import SampledCompletion, sample_chat_completions
from halo.inference.replies import matches_json_reply
from halo.model_loading.model_preparation import apply_family_patches
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
from halo.models.introspection.config_access import apply_config_overrides
from halo.rewards.graders.verifiable import accuracy_reward

logger = logging.getLogger(__name__)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_prompt_rows(path: Path) -> list[dict]:
    """The rows of a prompt JSONL; each needs ``id`` and ``prompt``, and ``answer`` where it is graded."""
    rows = read_jsonl(path)
    for index, row in enumerate(rows):
        if "id" not in row or "prompt" not in row:
            raise ValueError(f"{path} row {index} lacks an 'id' or 'prompt' field: {sorted(row)}")
    return rows


def build_conversation(prompt: str, instruction: str | None, system: str | None) -> list[dict]:
    """The chat a prompt row samples from: an optional system turn, and the prompt with ``instruction`` appended."""
    content = f"{prompt}\n\n{instruction}" if instruction else prompt
    messages = [{"role": "system", "content": system}] if system else []
    return [*messages, {"role": "user", "content": content}]


def accuracy_by_budget(graded: Sequence[dict], budgets: Sequence[int]) -> dict[str, float]:
    """Share of completions correct within each token budget: finished on a stop token in at most ``budget`` tokens
    and graded correct. Reads one sampling run at the largest budget, which is exact for a hard cap, since a cap
    changes no token before it."""
    if not graded:
        raise ValueError("accuracy_by_budget needs at least one graded completion")
    return {
        str(budget): sum(row["correct"] and row["finished"] and row["num_tokens"] <= budget for row in graded)
        / len(graded)
        for budget in budgets
    }


def summarize_graded(graded: Sequence[dict], budgets: Sequence[int]) -> dict:
    """Accuracy per budget, mean tokens over all completions and over correct ones, and the unfinished share."""
    correct = [row["num_tokens"] for row in graded if row["correct"] and row["finished"]]
    return {
        "completions": len(graded),
        "accuracy_by_budget": accuracy_by_budget(graded, budgets),
        "mean_tokens": sum(row["num_tokens"] for row in graded) / len(graded),
        "mean_tokens_correct": sum(correct) / len(correct) if correct else None,
        "unfinished_share": sum(not row["finished"] for row in graded) / len(graded),
    }


def _is_adapter_dir(model_path: str) -> bool:
    return (Path(model_path) / ADAPTER_CONFIG_FILE).exists()


def _base_model_path(model_path: str) -> str:
    """The base an adapter directory names, else ``model_path`` itself."""
    if _is_adapter_dir(model_path):
        return PeftConfig.from_pretrained(model_path).base_model_name_or_path
    return model_path


def resolve_loop_config(model_path: str, loop_num_passes: int | None):
    """The base config with ``loop_num_passes`` overridden, ``None`` when no override is asked. A model whose config
    declares no ``loop_num_passes`` raises, as the override would silently change nothing."""
    if loop_num_passes is None:
        return None
    if loop_num_passes < 1:
        raise ValueError(f"loop_num_passes must be >= 1, got {loop_num_passes}")
    config = AutoConfig.from_pretrained(_base_model_path(model_path))
    apply_config_overrides(config, {"loop_num_passes": loop_num_passes})
    return config


def resolve_pad_token(tokenizer, pad_token: str | None) -> str:
    """The pad token batched sampling left-pads with: the tokenizer's own, else ``pad_token``. Raises when neither
    exists, as a tokenizer without one refuses to pad (Inkling 2's release names none)."""
    if tokenizer.pad_token is not None:
        return tokenizer.pad_token
    if pad_token is None:
        raise ValueError(
            "The tokenizer has no pad token, and batched sampling pads its prompts. Pass --pad_token, the training "
            "config's pad_token (<|endoftext|> for Inkling 2)."
        )
    return pad_token


def load_sampling_model(model_path: str, loop_num_passes: int | None, pad_token: str | None):
    """``model_path`` (a full model or an adapter directory) and its tokenizer, on the visible GPUs in bf16 under the
    family patches training applies, finalized by ``load_model``, with the loop pass count overridden where asked."""
    config = resolve_loop_config(model_path, loop_num_passes) or AutoConfig.from_pretrained(
        _base_model_path(model_path)
    )
    apply_family_patches(config, None)
    model = load_model(
        model_path,
        "causal_lm",
        is_peft=_is_adapter_dir(model_path),
        config=config,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    model.eval()
    processing_class = load_processing_class(model_path) or load_processing_class(_base_model_path(model_path))
    if processing_class is None:
        raise ValueError(f"No tokenizer at {model_path} or its base")
    tokenizer = resolve_tokenizer(processing_class)
    tokenizer.pad_token = resolve_pad_token(tokenizer, pad_token)
    return model, tokenizer


def _graded_row(row: dict, conversation: list[dict], completion: SampledCompletion, verifier: str = "boxed") -> dict:
    graded = {**row, "messages": conversation, **asdict(completion)}
    if "answer" in row:
        if verifier == "json":
            graded["correct"] = matches_json_reply(completion.text, row["answer"])
        else:
            graded["correct"] = accuracy_reward([completion.text], [row["answer"]])[0] == 1.0
    return graded


def run_local_sampling(args: argparse.Namespace) -> dict:
    """Sample ``args.num_samples`` completions per prompt row, write them with their grades, and return the summary
    (also written to ``<output>.summary.json``): generation throughput always, accuracy when the rows carry answers."""
    rows = read_prompt_rows(args.prompts)
    verifier = getattr(args, "verifier", "boxed")
    if verifier == "json" and any(not isinstance(row.get("answer"), dict) for row in rows):
        raise ValueError("The JSON verifier requires an answer object in every prompt row")
    model, tokenizer = load_sampling_model(args.model, args.loop_num_passes, args.pad_token)
    stop_ids = resolve_eos_token_ids(tokenizer, model.config, getattr(model, "generation_config", None))
    logger.info(f"Stop tokens: {[(i, tokenizer.decode([i])) for i in sorted(stop_ids)]}")
    conversations = [build_conversation(row["prompt"], args.instruction, args.system) for row in rows]
    started = time.perf_counter()
    sampled = sample_chat_completions(
        model,
        tokenizer,
        conversations,
        num_samples=args.num_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size,
        stop_token_ids=sorted(stop_ids),
        pad_token_id=tokenizer.pad_token_id,
        seed=args.seed,
    )
    seconds = time.perf_counter() - started
    graded = [
        _graded_row(row, conversation, completion, verifier)
        for row, conversation, completions in zip(rows, conversations, sampled, strict=True)
        for completion in completions
    ]
    write_jsonl(args.output, graded)
    logger.info(f"Wrote {len(graded)} completions to {args.output}")
    generated = sum(row["num_tokens"] for row in graded)
    summary = {"generation_seconds": seconds, "generated_tokens": generated, "tokens_per_second": generated / seconds}
    if all("correct" in row for row in graded):
        summary.update(summarize_graded(graded, args.budgets or [args.max_new_tokens]))
    summary.update(
        model=args.model,
        verifier=verifier,
        loop_num_passes=args.loop_num_passes,
        seed=args.seed,
        instruction=args.instruction,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )
    Path(f"{args.output}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(f"Summary: {json.dumps(summary)}")
    return summary


def add_local_sampling_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model", required=True, help="a model id or directory, or a PEFT adapter directory")
    parser.add_argument("--verifier", choices=("boxed", "json"), default="boxed")
    parser.add_argument("--prompts", type=Path, required=True, help="JSONL with id, prompt and optionally answer")
    parser.add_argument("--output", type=Path, required=True, help="JSONL of completions; the summary goes beside it")
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=1.0, help="0 decodes greedily")
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=32, help="sequences per generate call")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--instruction", default=None, help="text appended to every prompt")
    parser.add_argument("--system", default=None, help="a system turn put before every prompt")
    parser.add_argument("--pad_token", default=None, help="the pad token, for a tokenizer naming none")
    parser.add_argument(
        "--loop_num_passes",
        type=int,
        default=None,
        help="override a looped model's pass count (Inkling-2-Mini ships 3)",
    )
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="*",
        default=None,
        help="token budgets the summary reports accuracy at (default: --max_new_tokens)",
    )
    return parser
