"""Batched sampling from a model loaded in this process: several completions per chat prompt, each with its token
count and whether it ended on a stop token. It serves models no rollout server can take."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SampledCompletion:
    text: str
    num_tokens: int
    # Ended on a stop token within the budget; a completion cut at ``max_new_tokens`` is not finished.
    finished: bool


def _completion_length(token_ids: list[int], stop_token_ids: frozenset[int]) -> tuple[int, bool]:
    """The tokens up to and including the first stop token, and whether one was reached."""
    for position, token_id in enumerate(token_ids):
        if token_id in stop_token_ids:
            return position + 1, True
    return len(token_ids), False


def sample_chat_completions(
    model,
    tokenizer,
    conversations: Sequence[list[dict]],
    *,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    batch_size: int,
    stop_token_ids: Sequence[int],
    pad_token_id: int,
    seed: int,
) -> list[list[SampledCompletion]]:
    """``num_samples`` completions for each conversation, in input order. Prompts render through the tokenizer's chat
    template with the generation prompt and are left-padded. ``temperature`` 0 decodes greedily. Raises on an empty
    stop-token set, which would leave every completion unfinished."""
    if not stop_token_ids:
        raise ValueError("sample_chat_completions needs at least one stop token id to tell a finished completion")
    if num_samples < 1 or batch_size < 1 or max_new_tokens < 1:
        raise ValueError(
            f"num_samples, batch_size and max_new_tokens must be >= 1, got {num_samples}, {batch_size}, "
            f"{max_new_tokens}"
        )
    stops = frozenset(stop_token_ids)
    prompts = [
        tokenizer.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        for conversation in conversations
    ]
    flat = [prompt for prompt in prompts for _ in range(num_samples)]
    device = next(model.parameters()).device
    # Explicit both ways: a checkpoint's generation_config can default to sampling.
    sampling = (
        {"do_sample": True, "temperature": temperature, "top_p": top_p} if temperature > 0 else {"do_sample": False}
    )
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    torch.manual_seed(seed)
    completions: list[SampledCompletion] = []
    try:
        for start in range(0, len(flat), batch_size):
            batch = tokenizer(
                flat[start : start + batch_size], return_tensors="pt", padding=True, add_special_tokens=False
            ).to(device)
            with torch.no_grad():
                output = model.generate(
                    **batch,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=sorted(stops),
                    pad_token_id=pad_token_id,
                    **sampling,
                )
            for row in output[:, batch["input_ids"].shape[1] :].tolist():
                length, finished = _completion_length(row, stops)
                # Special tokens kept (a reasoning marker is part of the reply); the stop token itself is not.
                text = tokenizer.decode(row[: length - finished], skip_special_tokens=False)
                completions.append(SampledCompletion(text=text, num_tokens=length, finished=finished))
    finally:
        tokenizer.padding_side = padding_side
    return [completions[i : i + num_samples] for i in range(0, len(completions), num_samples)]
