"""Strict JSON grading for local sampling and candidate selection."""

import pytest

from halo.inference.replies import matches_json_reply


@pytest.mark.parametrize(
    ("reply", "accepted"),
    [
        ('{"total":1,"currency":null}', True),
        ('{"currency":null,"total":1}', True),
        ('{"total":true,"currency":null}', False),
        ('{"total":1,"total":1,"currency":null}', False),
        ('{"total":1}', False),
        ('{"total":1,"currency":"USD"}', False),
        ('{"total":1,"currency":null} explanation', False),
        (
            '<|message_model|><|content_thinking|>{"total":1,"currency":null}<|end_message|>'
            '<|message_model|><|content_text|>{"total":2,"currency":null}<|end_message|>',
            False,
        ),
    ],
)
def test_json_verification_checks_the_final_object(reply, accepted):
    assert matches_json_reply(reply, {"total": 1, "currency": None}) is accepted


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
