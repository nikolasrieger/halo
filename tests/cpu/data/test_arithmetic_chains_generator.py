#!/usr/bin/env python
"""The arithmetic-chain generator: the same split and seed give the same rows, splits draw disjoint problems, and each
answer is the integer the problem's own operations produce when replayed from its text."""

import re

import pytest

from tests.common.repo import load_script_module

chains = load_script_module("scripts/before_training/generate_arithmetic_chains.py")


def test_rows_are_deterministic_per_split_and_seed():
    assert chains.build_rows("train", 0, 50, 3, 6) == chains.build_rows("train", 0, 50, 3, 6)
    assert chains.build_rows("train", 0, 50, 3, 6) != chains.build_rows("train", 1, 50, 3, 6)


def test_splits_do_not_share_problems():
    train = {r["prompt"] for r in chains.build_rows("train", 0, 2000, 4, 10)}
    held_out = {r["prompt"] for r in chains.build_rows("eval", 0, 500, 4, 10)}
    assert not train & held_out


def _replay(text: str) -> int:
    """Recompute a problem's answer from its sentences alone, one pattern per template."""
    sentences = re.split(r"(?<=[.?])\s+", text.split("\n\n")[0])
    q = int(re.search(r"has (\d+)", sentences[0]).group(1))
    for s in sentences[1:]:
        if m := re.search(r"delivery gives \w+ (\d+) more than (\d+) times as many", s):
            q += int(m.group(2)) * q + int(m.group(1))
        elif m := re.match(r"\w+ gives away (\d+) ", s):
            q -= int(m.group(1))
        elif m := re.search(r"then gets (\d+) more|A delivery adds (\d+)|receives (\d+) more", s):
            q += int(next(group for group in m.groups() if group is not None))
        elif m := re.search(r"^(\d+) .* are lost|uses up (\d+)", s):
            q -= int(m.group(1) or m.group(2))
        elif m := re.search(r"buys (\d+) times as many", s):
            q *= int(m.group(1)) + 1
        elif m := re.search(r"grows to (\d+) times", s):
            q *= int(m.group(1))
        elif m := re.search(r"into (\d+) boxes|among (\d+) people", s):
            q //= int(m.group(1) or m.group(2))
        elif m := re.search(r"sells (\d+)%", s):
            q -= q * int(m.group(1)) // 100
        elif m := re.search(r"worth (\d+) dollars", s):
            q *= int(m.group(1))
        elif not s.startswith("How many") and not s.startswith("What are"):
            raise AssertionError(f"no template matches {s!r}")
    return q


def test_answers_match_a_replay_of_the_text(subtests):
    for row in chains.build_rows("eval", 0, 300, 2, 10):
        with subtests.test(id=row["id"]):
            assert int(row["answer"]) == _replay(row["prompt"])
            assert int(row["answer"]) >= 0


def test_generated_questions_do_not_reuse_an_untracked_person():
    for row in chains.build_rows("eval", 7, 300, 4, 10):
        assert not re.search(r"\w+ has \d+ more than \d+ times as many", row["prompt"])
        assert not re.search(r"\b[A-Z]\w+ gives [A-Z]\w+ \d+|\b[A-Z]\w+ gives \d+ .* to [A-Z]\w+", row["prompt"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
