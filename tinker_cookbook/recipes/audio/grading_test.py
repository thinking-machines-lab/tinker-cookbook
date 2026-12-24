"""Unit tests for the shared audio grading helpers.

Pure-text tests run everywhere; WER tests skip without ``jiwer`` (installed
by the ``audio`` extra). No network and no audio files.
"""

from __future__ import annotations

import pytest
from tml_renderers import renderers

from tinker_cookbook.messages import Message, TrainOnWhat
from tinker_cookbook.parsing import ParseTermination
from tinker_cookbook.recipes.audio.grading import (
    clip_wer,
    corpus_wer,
    normalize_text,
    parse_response_text,
)
from tinker_cookbook.supervised.data import build_supervised_examples
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list


def test_normalize_text_strips_punctuation_and_case() -> None:
    assert normalize_text("Hello,   WORLD!") == "hello world"
    assert normalize_text("The (quick) brown-fox.") == "the quick brown fox"


def test_normalize_text_keeps_apostrophes() -> None:
    assert normalize_text("Don't STOP me now") == "don't stop me now"


def test_normalize_text_empty() -> None:
    assert normalize_text("...!?") == ""


def test_parse_response_text_strips_special_token_text_from_a_cut_off_reply() -> None:
    renderer = renderers.Inkling()
    user: Message = {"role": "user", "content": "Transcribe."}
    [(model_input, weights)] = build_supervised_examples(
        [user, {"role": "assistant", "content": "hello world"}],
        renderer,
        TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    )
    reply = [t for t, w in zip(model_input.to_ints(), weights.tolist()) if w > 0]
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list([user]))

    text, termination = parse_response_text(renderer, parser, reply[:-1])

    assert text == "hello world"
    assert termination == ParseTermination.MALFORMED


def test_clip_wer() -> None:
    pytest.importorskip("jiwer")
    assert clip_wer("hello world", "hello world") == 0.0
    assert clip_wer("Hello, World!", "hello world") == 0.0  # normalized before scoring
    assert clip_wer("hello world", "hello there world") == pytest.approx(0.5)
    assert clip_wer("hello world", "") == pytest.approx(1.0)
    assert clip_wer("", "anything at all") == 0.0  # empty-reference convention


def test_corpus_wer_is_corpus_level_not_mean() -> None:
    pytest.importorskip("jiwer")
    refs = ["a b c d", "x"]
    hyps = ["a b c d", "y"]
    # 1 error over 5 reference words, not mean(0.0, 1.0) = 0.5.
    assert corpus_wer(refs, hyps) == pytest.approx(0.2)


def test_corpus_wer_skips_empty_references() -> None:
    pytest.importorskip("jiwer")
    assert corpus_wer(["", "a b"], ["ignored", "a b"]) == 0.0
    assert corpus_wer([], []) == 0.0


def test_corpus_wer_is_unbounded_under_insertions() -> None:
    """Documents the known sharp edge: one rambling hypothesis contributes
    WER >> 1 on its clip (insertions count as errors), so early evals of an
    untrained model at temperature 1 can spike well past 1.0."""
    pytest.importorskip("jiwer")
    assert corpus_wer(["a b c d"], ["x " * 100]) > 1.0
