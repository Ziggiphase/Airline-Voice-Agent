import pytest
from pydantic import ValidationError

from schemas import ClassificationResult


def test_valid_classification_passes():
    result = ClassificationResult(
        category="baggage", sentiment="negative", urgency="normal",
        summary_en="Bag lost.",
    )
    assert result.category == "baggage"


def test_unknown_category_is_rejected():
    with pytest.raises(ValidationError):
        ClassificationResult(
            category="lost_pet",  # not in the finalized taxonomy
            sentiment="negative",
            summary_en="Not a real category.",
        )


def test_unknown_sentiment_is_rejected():
    with pytest.raises(ValidationError):
        ClassificationResult(
            category="baggage",
            sentiment="furious",  # only positive/negative/neutral are valid
            summary_en="Bag lost.",
        )


def test_confidence_out_of_range_is_rejected():
    with pytest.raises(ValidationError):
        ClassificationResult(
            category="baggage", sentiment="negative", summary_en="x",
            confidence=1.5,
        )


def test_defaults_are_sane():
    result = ClassificationResult(
        category="compliment_feedback", sentiment="positive", summary_en="Nice.",
    )
    assert result.urgency == "normal"
    assert result.confidence == 0.8
