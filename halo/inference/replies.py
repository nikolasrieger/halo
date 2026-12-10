"""Parse model reply text and verify structured answers."""

import json
import re

# One message of a sampled Inkling reply: its thinking or its answer text, each opened by a model-turn header.
_REPLY_MESSAGE = re.compile(r"<\|message_model\|><\|content_(thinking|text)\|>(.*?)<\|end_message\|>", re.DOTALL)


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


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return result


def _same_json(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_same_json(actual[key], value) for key, value in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_same_json(a, b) for a, b in zip(actual, expected, strict=True))
    return actual == expected


def matches_json_reply(text: str, expected: dict) -> bool:
    """Match the final JSON object, including value types and explicit nulls."""
    try:
        _, answer = split_reply(text)
        actual = json.loads(answer, object_pairs_hook=_unique_object)
    except ValueError:
        return False
    return _same_json(actual, expected)
