import pytest

from benchmark.metrics import compute_wer_cer


def test_identical_strings_score_zero():
    wer, cer = compute_wer_cer("hello world", "hello world")
    assert wer == 0.0
    assert cer == 0.0


def test_completely_wrong_hypothesis_scores_positive_wer():
    wer, cer = compute_wer_cer("mo fe lo si oko", "completely unrelated text")
    assert wer > 0.0
    assert cer > 0.0


def test_case_and_punctuation_are_ignored():
    wer, _ = compute_wer_cer("Hello, World!", "hello world")
    assert wer == 0.0


def test_empty_reference_raises():
    with pytest.raises(ValueError):
        compute_wer_cer("", "some hypothesis")


def test_partial_match_is_between_zero_and_one():
    wer, cer = compute_wer_cer(
        "my bag did not arrive at the belt",
        "my bag did not arrive at belt",  # missing "the"
    )
    assert 0.0 < wer < 1.0
    assert 0.0 < cer < 1.0
