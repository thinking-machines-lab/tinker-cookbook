"""Tests for the local IFEval instruction verifier."""

import pytest

from tinker_cookbook.eval.benchmarks._ifeval_verify import verify_instruction

CAPITAL_WORD_FREQUENCY = "change_case:capital_word_frequency"


class TestCapitalWordFrequency:
    """``capital_word_frequency`` counts words written in all capital letters.

    Sentence-initial capitals and proper nouns are not all-capital words, so
    ordinary prose must not satisfy an "at least N" constraint by itself.
    """

    @pytest.mark.parametrize(
        "response, frequency",
        [
            ("The quick brown fox jumps over the lazy dog. It was sunny in Paris.", 1),
            ("Dear Hiring Manager, I am writing to apply.", 2),
        ],
    )
    def test_capitalized_words_do_not_count(self, response: str, frequency: int):
        kwargs = {"capital_relation": "at least", "capital_frequency": frequency}
        assert verify_instruction(CAPITAL_WORD_FREQUENCY, response, kwargs) is False

    def test_all_caps_words_count(self):
        response = "Skills: PYTHON, SQL and STRONG communication."
        at_least = {"capital_relation": "at least", "capital_frequency": 3}
        assert verify_instruction(CAPITAL_WORD_FREQUENCY, response, at_least) is True
        at_least_more = {"capital_relation": "at least", "capital_frequency": 4}
        assert verify_instruction(CAPITAL_WORD_FREQUENCY, response, at_least_more) is False

    def test_single_letter_words_count_as_all_caps(self):
        # Matches the reference checker: str.isupper() is True for "I" and "A".
        kwargs = {"capital_relation": "at least", "capital_frequency": 1}
        assert verify_instruction(CAPITAL_WORD_FREQUENCY, "I went home.", kwargs) is True

    def test_at_most_counts_only_all_caps_words(self):
        response = "The Report Is Ready. Only ONE word is in all caps."
        kwargs = {"capital_relation": "at most", "capital_frequency": 1}
        assert verify_instruction(CAPITAL_WORD_FREQUENCY, response, kwargs) is True
