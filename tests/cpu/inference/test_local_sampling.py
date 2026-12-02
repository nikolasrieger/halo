#!/usr/bin/env python
"""In-process sampling and its graded summary: completions group per prompt in order, a stop token ends and finishes
a completion, a cap leaves it unfinished, per-budget accuracy counts only finished correct completions within the
budget, and the loop pass-count override reaches a looped config and refuses an unlooped one."""

from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig

from halo.entrypoints.local_generation import (
    accuracy_by_budget,
    build_conversation,
    resolve_loop_config,
    resolve_pad_token,
)
from halo.inference.local_sampling import sample_chat_completions
from tests.common.inkling2 import tiny_inkling2_loop_config

PAD, STOP = 0, 1


class _Tokenizer:
    """Characters are token ids offset by 10; each rendered prompt is its user text."""

    padding_side = "right"

    def apply_chat_template(self, conversation, add_generation_prompt, tokenize):
        assert add_generation_prompt and not tokenize
        return conversation[-1]["content"]

    def __call__(self, texts, return_tensors, padding, add_special_tokens):
        assert self.padding_side == "left"
        width = max(len(t) for t in texts)
        ids = [[PAD] * (width - len(t)) + [ord(c) + 10 for c in t] for t in texts]
        return _Batch({"input_ids": torch.tensor(ids)})

    def decode(self, ids, skip_special_tokens):
        return "".join(chr(i - 10) for i in ids if i not in (PAD, STOP))


class _Batch(dict):
    def to(self, device):
        return self


class _Model:
    """Replies to a prompt ending in 'f' with 'ok' and a stop token, to any other with 'x' until the cap."""

    def __init__(self):
        self.calls = 0

    def parameters(self):
        yield torch.zeros(1)

    def generate(self, input_ids, max_new_tokens, eos_token_id, pad_token_id, **sampling):
        self.calls += 1
        rows = []
        for row in input_ids.tolist():
            reply = [ord("o") + 10, ord("k") + 10, STOP] if row[-1] == ord("f") + 10 else [ord("x") + 10] * 99
            reply = (reply + [pad_token_id] * max_new_tokens)[:max_new_tokens]
            rows.append(row + reply)
        return torch.tensor(rows)


def _sample(conversations, *, num_samples=2, max_new_tokens=5, batch_size=3):
    tokenizer, model = _Tokenizer(), _Model()
    out = sample_chat_completions(
        model,
        tokenizer,
        conversations,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        temperature=1.0,
        top_p=1.0,
        batch_size=batch_size,
        stop_token_ids=[STOP],
        pad_token_id=PAD,
        seed=0,
    )
    return out, tokenizer, model


def test_completions_group_per_prompt_and_stop_tokens_finish_them():
    out, tokenizer, model = _sample([[{"role": "user", "content": "f"}], [{"role": "user", "content": "gg"}]])
    assert [len(group) for group in out] == [2, 2]
    assert all(c.text == "ok" and c.num_tokens == 3 and c.finished for c in out[0])
    assert all(c.text == "xxxxx" and c.num_tokens == 5 and not c.finished for c in out[1])
    assert model.calls == 2  # 4 sequences in batches of 3
    assert tokenizer.padding_side == "right"


def test_empty_stop_set_is_refused():
    with pytest.raises(ValueError, match="stop token"):
        sample_chat_completions(
            _Model(),
            _Tokenizer(),
            [[{"role": "user", "content": "f"}]],
            num_samples=1,
            max_new_tokens=4,
            temperature=0.0,
            top_p=1.0,
            batch_size=1,
            stop_token_ids=[],
            pad_token_id=PAD,
            seed=0,
        )


def test_accuracy_by_budget_counts_finished_correct_within_budget():
    graded = [
        {"correct": True, "finished": True, "num_tokens": 100},
        {"correct": True, "finished": True, "num_tokens": 600},
        {"correct": True, "finished": False, "num_tokens": 50},
        {"correct": False, "finished": True, "num_tokens": 10},
    ]
    assert accuracy_by_budget(graded, [64, 512, 1024]) == {"64": 0.0, "512": 0.25, "1024": 0.5}


def test_build_conversation_appends_instruction_after_prompt():
    conversation = build_conversation("2+2?", "Be concise.", "sys")
    assert conversation == [{"role": "system", "content": "sys"}, {"role": "user", "content": "2+2?\n\nBe concise."}]
    assert build_conversation("q", None, None) == [{"role": "user", "content": "q"}]


def test_loop_override_reaches_text_config(tmp_path):
    tiny_inkling2_loop_config().save_pretrained(tmp_path)
    config = resolve_loop_config(str(tmp_path), 1)
    assert config.text_config.loop_num_passes == 1
    assert resolve_loop_config(str(tmp_path), None) is None


def test_loop_override_refused_on_unlooped_model(tmp_path):
    LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2).save_pretrained(
        tmp_path
    )
    with pytest.raises(ValueError, match="loop_num_passes"):
        resolve_loop_config(str(tmp_path), 2)


def test_override_requires_a_positive_pass_count(tmp_path):
    with pytest.raises(ValueError, match=">= 1"):
        resolve_loop_config(str(tmp_path), 0)


def test_pad_token_prefers_the_tokenizers_own_and_refuses_none():
    assert resolve_pad_token(SimpleNamespace(pad_token="<own>"), "<given>") == "<own>"
    assert resolve_pad_token(SimpleNamespace(pad_token=None), "<given>") == "<given>"
    with pytest.raises(ValueError, match="--pad_token"):
        resolve_pad_token(SimpleNamespace(pad_token=None), None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
