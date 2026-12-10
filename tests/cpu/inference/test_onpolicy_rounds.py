#!/usr/bin/env python
"""The on-policy rounds driver: each round samples from the previous round's merged policy, keeps only finished
correct completions (the shortest per prompt), trains from that policy with the anchor on the original base, merges
the round's last adapter, skips rounds already complete, and raises instead of training on nothing."""

import argparse
import json
from pathlib import Path

import pytest
import yaml

from halo.entrypoints.local_generation import write_jsonl
from halo.entrypoints.onpolicy_rounds import (
    ROUND_DONE_FILE,
    add_onpolicy_rounds_args,
    attach_solutions,
    build_distill_rows,
    reply_plain_text,
    run_rounds,
)
from halo.inference.replies import split_reply


def _arg(command, flag):
    return command[command.index(flag) + 1]


class _FakeRuns:
    """Stands in for the sampling, training and merge processes: writes what each would, records each command."""

    def __init__(self, replies):
        self.replies = replies  # prompt id -> list of (text, num_tokens, finished, correct)
        self.commands = []

    def __call__(self, command):
        self.commands.append(list(command))
        script = Path(next(part for part in command if part.endswith(".py"))).name
        if script == "local_sample.py":
            prompts = [json.loads(line) for line in Path(_arg(command, "--prompts")).read_text().splitlines()]
            rows = [
                {
                    **p,
                    "messages": [{"role": "user", "content": p["prompt"]}],
                    "text": text,
                    "num_tokens": tokens,
                    "finished": finished,
                    "correct": correct,
                }
                for p in prompts
                for text, tokens, finished, correct in self.replies[p["id"]]
            ]
            write_jsonl(Path(_arg(command, "--output")), rows)
        elif script == "self_distill.py":
            config = yaml.safe_load(Path(command[-1]).read_text())
            for step in (4, 12):
                checkpoint = Path(config["output_dir"]) / f"checkpoint-{step}"
                checkpoint.mkdir(parents=True)
                (checkpoint / "adapter_config.json").write_text("{}")
        elif script == "merge_peft_adapters.py":
            Path(_arg(command, "--output_dir")).mkdir(parents=True)

    def scripts(self, name):
        return [c for c in self.commands if any(part.endswith(name) for part in c)]


def _setup(tmp_path, **overrides):
    prompts = tmp_path / "prompts.jsonl"
    write_jsonl(
        prompts,
        [
            {"id": "a", "prompt": "1+1", "answer": "2"},
            {"id": "b", "prompt": "2+2", "answer": "4"},
            {"id": "c", "prompt": "3+3", "answer": "6"},
        ],
    )
    traces = tmp_path / "traces.jsonl"
    write_jsonl(
        traces,
        [
            {"id": "a", "prompt": "1+1", "text": "long a", "num_tokens": 90, "finished": True, "correct": True},
            {"id": "a", "prompt": "1+1", "text": "longer a", "num_tokens": 120, "finished": True, "correct": True},
            {"id": "b", "prompt": "2+2", "text": "wrong b", "num_tokens": 50, "finished": True, "correct": False},
            {"id": "c", "prompt": "3+3", "text": "cut c", "num_tokens": 20, "finished": False, "correct": True},
            {"id": "c", "prompt": "3+3", "text": "long c", "num_tokens": 80, "finished": True, "correct": True},
        ],
    )
    template = tmp_path / "train.yaml"
    template.write_text(
        yaml.safe_dump(
            {
                "model_name_or_path": "x",
                "dataset": ["y"],
                "reference_kl_coef": 0.05,
                "model_init_kwargs": {"trust_remote_code": False},
            }
        )
    )
    argv = [
        "--base_model",
        "base/model",
        "--train_config",
        str(template),
        "--prompts",
        str(prompts),
        "--traces",
        str(traces),
        "--output_dir",
        str(tmp_path / "out"),
        "--rounds",
        "2",
        "--keep_per_prompt",
        "1",
        "--loop_num_passes",
        "2",
    ]
    for key, value in overrides.items():
        argv += [f"--{key}", str(value)]
    return add_onpolicy_rounds_args(argparse.ArgumentParser()).parse_args(argv)


_REPLIES = {
    "a": [("short a", 10, True, True), ("mid a", 30, True, True), ("bad a", 5, True, False)],
    "c": [("cut c", 3, False, True), ("ok c", 40, True, True)],
}


def test_each_round_samples_from_the_previous_rounds_merged_policy(tmp_path):
    runs = _FakeRuns(_REPLIES)
    records = run_rounds(_setup(tmp_path), run_command=runs)
    out = tmp_path / "out"
    assert [_arg(c, "--model") for c in runs.scripts("local_sample.py")] == ["base/model", str(out / "round_1/merged")]
    assert [r["policy"] for r in records] == ["base/model", str(out / "round_1/merged")]
    assert [_arg(c, "--adapter_dir") for c in runs.scripts("merge_peft_adapters.py")] == [
        str(out / f"round_{k}/train/checkpoint-12") for k in (1, 2)
    ]
    assert all(_arg(c, "--loop_num_passes") == "2" for c in runs.scripts("local_sample.py"))


def test_round_config_trains_from_policy_anchored_on_base(tmp_path):
    run_rounds(_setup(tmp_path), run_command=_FakeRuns(_REPLIES))
    config = yaml.safe_load((tmp_path / "out/round_2/train.yaml").read_text())
    assert config["model_name_or_path"] == str(tmp_path / "out/round_1/merged")
    assert config["reference_model_name_or_path"] == "base/model"
    assert config["dataset"] == [str(tmp_path / "out/round_2/distill.jsonl")]
    assert config["output_dir"] == str(tmp_path / "out/round_2/train")
    assert config["model_init_kwargs"] == {"trust_remote_code": False, "loop_num_passes": 2}


def test_only_finished_correct_shortest_completions_train(tmp_path):
    run_rounds(_setup(tmp_path), run_command=_FakeRuns(_REPLIES))
    rows = [json.loads(line) for line in (tmp_path / "out/round_1/distill.jsonl").read_text().splitlines()]
    assert {(r["id"], r["messages"][-1]["content"], r["solution"]) for r in rows} == {
        ("a", "short a", "long a"),
        ("c", "ok c", "long c"),
    }
    assert all(r["messages"][-1]["role"] == "assistant" for r in rows)


def test_solutions_are_the_shortest_verified_trace_within_the_cap():
    prompts = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    traces = [
        {"id": "a", "text": "long", "num_tokens": 40, "finished": True, "correct": True},
        {"id": "a", "text": "short", "num_tokens": 20, "finished": True, "correct": True},
        {"id": "b", "text": "wrong", "num_tokens": 3, "finished": True, "correct": False},
        {"id": "c", "text": "too long", "num_tokens": 900, "finished": True, "correct": True},
    ]
    assert attach_solutions(prompts, traces, max_solution_tokens=100) == [{"id": "a", "solution": "short"}]


def test_prompts_without_an_answer_are_refused(tmp_path):
    args = _setup(tmp_path)
    write_jsonl(args.prompts, [{"id": "a", "prompt": "1+1"}])
    with pytest.raises(ValueError, match="no 'answer'"):
        run_rounds(args, run_command=_FakeRuns(_REPLIES))


def test_pad_token_is_forwarded_to_sampling(tmp_path):
    runs = _FakeRuns(_REPLIES)
    run_rounds(_setup(tmp_path, pad_token="<pad>"), run_command=runs)
    assert all(_arg(c, "--pad_token") == "<pad>" for c in runs.scripts("local_sample.py"))


def test_complete_rounds_are_skipped_on_rerun(tmp_path):
    args = _setup(tmp_path)
    run_rounds(args, run_command=_FakeRuns(_REPLIES))
    rerun = _FakeRuns(_REPLIES)
    records = run_rounds(args, run_command=rerun)
    assert rerun.commands == []
    assert [r["round"] for r in records] == [1, 2]
    assert (tmp_path / "out/round_2" / ROUND_DONE_FILE).exists()


def test_a_round_with_nothing_verified_raises(tmp_path):
    replies = {"a": [("bad", 5, True, False)], "c": [("cut", 9, False, True)]}
    runs = _FakeRuns(replies)
    with pytest.raises(ValueError, match="kept no correct finished completion"):
        run_rounds(_setup(tmp_path), run_command=runs)
    assert runs.scripts("self_distill.py") == []


def test_a_round_without_a_saved_adapter_raises(tmp_path):
    class _NoSave(_FakeRuns):
        def __call__(self, command):
            if not any(part.endswith("self_distill.py") for part in command):
                super().__call__(command)

    with pytest.raises(FileNotFoundError, match="save_strategy"):
        run_rounds(_setup(tmp_path), run_command=_NoSave(_REPLIES))


def test_distill_rows_keep_the_shortest_per_prompt():
    samples = [
        {
            "id": "p",
            "messages": [{"role": "user", "content": "q"}],
            "text": t,
            "num_tokens": n,
            "finished": True,
            "correct": True,
            "answer": "1",
        }
        for t, n in (("b", 9), ("a", 4), ("c", 7))
    ]
    rows = build_distill_rows(samples, {"p": "sol"}, keep_per_prompt=2)
    assert [r["messages"][-1]["content"] for r in rows] == ["a", "c"]


_THINKING = "<|message_model|><|content_thinking|>work it out<|end_message|>"
_TEXT = "<|message_model|><|content_text|>The answer is \\boxed{4}.<|end_message|>"


def test_a_sampled_reply_splits_into_reasoning_and_answer_text():
    assert split_reply(_THINKING + _TEXT) == ("work it out", "The answer is \\boxed{4}.")
    assert split_reply(_TEXT) == (None, "The answer is \\boxed{4}.")
    assert split_reply("plain reply") == (None, "plain reply")


def test_a_reply_with_a_header_but_not_wholly_messages_raises():
    with pytest.raises(ValueError, match="not a sequence of thinking and text messages"):
        split_reply(_THINKING + "stray text")


def test_the_hint_is_plain_text_without_control_tokens():
    assert reply_plain_text(_THINKING + _TEXT) == "work it out\n\nThe answer is \\boxed{4}."


def test_distill_rows_store_the_reply_in_the_fields_the_template_renders():
    sample = {
        "id": "p",
        "messages": [{"role": "user", "content": "q"}],
        "text": _THINKING + _TEXT,
        "num_tokens": 9,
        "finished": True,
        "correct": True,
        "answer": "4",
    }
    (row,) = build_distill_rows([sample], {"p": "sol"}, keep_per_prompt=1)
    assert row["messages"][-1] == {
        "role": "assistant",
        "content": "The answer is \\boxed{4}.",
        "reasoning_content": "work it out",
    }


def test_solutions_drop_the_control_tokens_of_the_trace():
    traces = [{"id": "a", "text": _THINKING + _TEXT, "num_tokens": 20, "finished": True, "correct": True}]
    (row,) = attach_solutions([{"id": "a"}], traces, max_solution_tokens=100)
    assert row["solution"] == "work it out\n\nThe answer is \\boxed{4}."


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
