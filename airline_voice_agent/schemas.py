"""
Shared data models. Pydantic gives us validation for free, which matters
most for the classifier output (an LLM's JSON is only as good as what you
enforce on the way in).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

from config import CATEGORIES, SENTIMENTS

Category = Literal[
    "baggage", "delay", "cancellation", "staff_conduct", "compliment_feedback"
]
Sentiment = Literal["positive", "negative", "neutral"]


class TranscriptResult(BaseModel):
    """Output of a single ASR model on a single audio clip."""

    model_name: str
    transcript: str
    language_code: str
    latency_seconds: float
    raw_response: dict = Field(default_factory=dict)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


class Entities(BaseModel):
    """Details mentioned by the traveler; None means not mentioned.

    Named fields rather than a free-form dict, because OpenAI's strict
    structured outputs do not accept open-ended objects.
    """

    flight_number: Optional[str] = None
    date: Optional[str] = None
    location: Optional[str] = None


class ClassificationResult(BaseModel):
    """Structured output of the agentic 'understanding' step."""

    category: Category
    sentiment: Sentiment
    urgency: Literal["low", "normal", "high"] = "normal"
    summary_en: str = Field(..., description="One-sentence English summary")
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)
    entities: Entities = Field(default_factory=Entities)


class Ticket(BaseModel):
    """A logged, routed feedback item — the 'agentic action' artifact."""

    reference: str
    category: Category
    sentiment: Sentiment
    urgency: str
    department: str
    summary_en: str
    source_transcript: str
    source_language: str
    is_alert: bool = False
    entities: Entities = Field(default_factory=Entities)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BenchmarkRecord(BaseModel):
    """One row of the model-comparison benchmark report."""

    sample_id: str
    language_pair: str
    model_name: str
    reference_transcript: Optional[str] = None
    hypothesis_transcript: str
    wer: Optional[float] = None
    cer: Optional[float] = None
    meaning_preserved_score: Optional[float] = None  # 1-5, LLM-judged
    latency_seconds: float = 0.0
    error: Optional[str] = None
