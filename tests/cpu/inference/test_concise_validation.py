"""Frozen validation rejects source changes, compares matching items, and escapes evidence text."""

import json
import sys
from pathlib import Path

import pytest

from scripts.benchmarks.concise_reasoning import analysis, prepare, report, validate


def _row(*, prompt="question", answer="4", tokens=20, correct=True, finished=True, cap=64):
    return {
        "prompt": prompt,
        "answer": answer,
        "num_tokens": tokens,
        "correct": correct,
        "finished": finished,
        "generation_cap": cap,
    }


def test_pinned_gsm8k_refuses_tampering_before_reading_the_generator():
    with pytest.raises(ValueError, match="differs from pinned"):
        prepare.build_validation_rows(b"changed dataset", Path("missing-generator.py"))


def test_validation_refuses_changed_items_before_launching_a_sampler(tmp_path, monkeypatch):
    items, metadata, output = (tmp_path / name for name in ("items.jsonl", "metadata.json", "output.jsonl"))
    items.write_text('{"id":"tampered"}\n')
    metadata.write_text(json.dumps({"items_sha256": "0" * 64}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate.py",
            "--model",
            "unused",
            "--items",
            str(items),
            "--metadata",
            str(metadata),
            "--output",
            str(output),
        ],
    )

    def forbidden_launch(*args, **kwargs):
        pytest.fail("A sampler must not launch after a frozen-data mismatch")

    monkeypatch.setattr(validate.subprocess, "run", forbidden_launch)
    with pytest.raises(ValueError, match="recorded SHA256"):
        validate.main()
    assert not output.exists()


def test_paired_analysis_refuses_missing_item_or_seed():
    with pytest.raises(ValueError, match="item/seed sets differ"):
        analysis.paired_analysis({("a", 0): _row()}, {("a", 1): _row()}, [64], draws=100)


@pytest.mark.parametrize("changed", [{"prompt": "another question"}, {"answer": "5"}])
def test_paired_analysis_refuses_changed_prompt_or_gold_answer(changed):
    with pytest.raises(ValueError, match="prompt or answer differs"):
        analysis.paired_analysis({("a", 0): _row()}, {("a", 0): {**_row(), **changed}}, [64], draws=100)


def test_accuracy_requires_correct_finished_reply_inside_budget():
    rows = [
        _row(tokens=10),
        _row(tokens=9, finished=False),
        _row(tokens=8, correct=False),
        _row(tokens=11),
    ]
    summary = analysis.summarize(rows, [9, 10, 11])
    assert [summary["accuracy_by_budget"][str(cap)]["correct"] for cap in (9, 10, 11)] == [0, 1, 2]
    assert summary["unfinished"] == 1
    assert summary["finished_incorrect"] == 1
    assert summary["unfinished_with_correct_box"] == 1


def test_analysis_refuses_accuracy_budgets_beyond_observed_generation():
    with pytest.raises(ValueError, match="exceeds a recorded generation cap"):
        analysis.paired_analysis({("a", 0): _row(cap=32)}, {("a", 0): _row(cap=64)}, [64], draws=100)


def test_constant_paired_token_change_has_zero_width_bootstrap_interval():
    before = {(item, seed): _row(tokens=30) for item in ("a", "b") for seed in (0, 1)}
    after = {(item, seed): _row(tokens=20) for item in ("a", "b") for seed in (0, 1)}
    result = analysis.paired_analysis(before, after, [64], draws=100)
    assert result["token_difference"]["mean"] == -10
    assert result["token_difference"]["bootstrap95"] == [-10, -10]
    assert result["token_difference"]["unique_items"] == 2
    assert result["paired_outcomes"]["64"]["both_correct"] == 4


def test_grouped_analysis_retains_aggregate_and_seed_with_opposite_suite_effects():
    before = {
        ("a", 0): {**_row(tokens=30), "suite": "arithmetic"},
        ("b", 0): {**_row(tokens=10), "suite": "external"},
    }
    after = {
        ("a", 0): {**before[("a", 0)], "num_tokens": 10},
        ("b", 0): {**before[("b", 0)], "num_tokens": 30, "correct": False},
    }
    result = analysis.paired_analysis(before, after, [64], draws=100, group_by="suite")
    assert result["baseline"]["count"] == 2
    assert result["token_difference"]["mean"] == 0
    assert list(result["by_group"]) == ["arithmetic", "external"]
    assert result["by_group"]["arithmetic"]["token_difference"]["mean"] == -20
    external = result["by_group"]["external"]
    assert external["token_difference"]["mean"] == 20
    assert external["paired_outcomes"]["64"]["baseline_only_correct"] == 1
    assert external["per_seed"][0]["seed"] == 0


@pytest.mark.parametrize("group", [None, "", " ", 3, "another-suite"])
def test_grouped_analysis_refuses_missing_empty_or_mismatched_groups(group):
    before = {("a", 0): {**_row(), "suite": "arithmetic"}}
    after = {("a", 0): {**_row(), "suite": group}}
    with pytest.raises(ValueError, match="group field"):
        analysis.paired_analysis(before, after, [64], draws=100, group_by="suite")
    with pytest.raises(ValueError, match="group field"):
        analysis.paired_analysis(after, before, [64], draws=100, group_by="suite")


def test_grouped_analysis_refuses_one_item_assigned_to_different_suites_across_seeds():
    rows = {("a", seed): {**_row(), "suite": suite} for seed, suite in enumerate(("first", "second"))}
    with pytest.raises(ValueError, match="changes between generation seeds"):
        analysis.paired_analysis(rows, rows, [64], draws=100, group_by="suite")


def test_report_escapes_labels_paths_and_embedded_analysis_text():
    attack = '<script>alert("injected")</script>'
    result = analysis.paired_analysis({("a", 0): _row()}, {("a", 0): _row(tokens=10)}, [64], draws=100)
    result["sources"] = {"baseline": attack}
    rendered = report.render_report([(attack, attack, {"accuracy_by_budget": {"64": 1.0}, "completions": 1})], result)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "&lt;/script&gt;" in rendered


def test_duplicate_check_catches_case_and_punctuation_variants(tmp_path):
    train, evaluation = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    train.write_text(json.dumps({"prompt": "Count 42 bolts!"}) + "\n")
    evaluation.write_text(json.dumps({"prompt": "count 42 BOLTS."}) + "\n")
    result = analysis.duplicate_check([train], [evaluation])
    assert result["exact_matches"] == 0
    assert result["normalized_matches"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
