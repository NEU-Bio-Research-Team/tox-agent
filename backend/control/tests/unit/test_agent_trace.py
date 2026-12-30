"""The chat's live log: reasoning and tool arguments.

Display only. Reasoning is mirrored as its own event type -- never as message
text, which stays unpersisted until an answer is validated -- and it is
throttled so a long thought is a handful of rows, not one per token.
"""
from __future__ import annotations

from toxagent.harness.gateway.completion import REASONING_MAX_CHARS, _ReasoningMirror
from toxagent.domain.public_progress import ARGUMENTS_PREVIEW_CHARS, public_arguments_preview


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_the_mirror_throttles_a_streaming_part_and_always_sends_the_last_word():
    clock = _Clock()
    mirror = _ReasoningMirror(clock=clock)
    assert mirror.accept({"part_id": "p", "text": "a"})["text"] == "a"
    clock.now = 0.3
    assert mirror.accept({"part_id": "p", "text": "ab"}) is None
    clock.now = 1.5
    assert mirror.accept({"part_id": "p", "text": "abc"})["text"] == "abc"
    clock.now = 1.6
    final = mirror.accept({"part_id": "p", "text": "abcd", "done": True})
    assert final["text"] == "abcd" and final["done"] is True
    # Nothing after the end of a part.
    assert mirror.accept({"part_id": "p", "text": "abcde"}) is None


def test_held_reasoning_is_flushed_when_the_turn_ends():
    clock = _Clock()
    mirror = _ReasoningMirror(clock=clock)
    mirror.accept({"part_id": "p", "text": "a"})
    mirror.accept({"part_id": "p", "text": "ab"})
    flushed = mirror.flush()
    assert [(item["text"], item["done"]) for item in flushed] == [("ab", True)]
    assert mirror.flush() == []


def test_a_long_thought_keeps_its_tail_and_says_it_was_cut():
    shaped = _ReasoningMirror().accept({"part_id": "p", "text": "x" * (REASONING_MAX_CHARS + 10)})
    assert len(shaped["text"]) == REASONING_MAX_CHARS
    assert shaped["truncated"] is True and shaped["chars"] == REASONING_MAX_CHARS + 10


def test_a_reading_calls_arguments_preview_is_one_bounded_line():
    assert public_arguments_preview("get_analysis_slice", {}) is None
    assert public_arguments_preview("read_scientific_skill",
                                    {"skill_id": "assess-conflicting-evidence"}) == \
        '{"skill_id": "assess-conflicting-evidence"}'
    long = public_arguments_preview("search_toxicology_evidence", {"query": "q" * 1000})
    assert len(long) <= ARGUMENTS_PREVIEW_CHARS and "…" in long
