"""
Classifies a transcript into (category, sentiment, urgency, entities) using
a prompted LLM rather than a trained classifier.

Why prompting instead of training: we have no labeled airport-complaint
dataset, and won't get one in time for the submission deadline. A few
well-chosen examples in the prompt (few-shot) get us usable structured
output today; a trained classifier is a reasonable Phase 2 upgrade once
real ticket data starts accumulating in production.

Uses OpenAI's structured-outputs mode (`.parse()`), which validates the
model's JSON against the Pydantic schema for you and raises if it can't
be coerced -- much less fragile than hand-parsing `json.loads()` on a
chat completion string.
"""

from __future__ import annotations

from openai import OpenAI

from config import CLASSIFIER_MODEL, OPENAI_API_KEY, ROUTING_MAP
from schemas import ClassificationResult

_SYSTEM_PROMPT = f"""\
You classify airline/airport customer feedback transcripts, which may be
code-switched between English and a local African language, and may contain
transcription noise or minor errors.

Categories (choose exactly one): {", ".join(ROUTING_MAP)}
- baggage: lost, damaged, delayed, or mishandled baggage
- delay: flight delayed but not cancelled
- cancellation: flight cancelled
- staff_conduct: complaint or praise about staff behavior/service
- compliment_feedback: general positive or constructive feedback not tied
  to a specific operational failure above

Sentiment: positive, negative, or neutral -- how the traveler feels about
what happened, not the topic itself. A compliment is positive even though
it's filed under compliment_feedback; a *complaint* filed as
compliment_feedback (e.g. unsolicited constructive criticism) is negative.

Urgency: "high" for safety issues, missed connections, or a cancellation
with clear downstream harm; "low" for compliments and minor feedback;
"normal" otherwise.

Always extract any flight number, date, or named location mentioned into
`entities`. Do not invent details that aren't in the transcript.
Write `summary_en` as one plain English sentence, even if the source
transcript is code-switched.
"""

# A handful of worked examples covering each category, used as few-shot
# context. Keeping these short and in English keeps token cost low while
# still anchoring the model's category boundaries; the model generalizes
# fine to code-switched input at inference time without needing
# code-switched examples here.
_FEW_SHOT_EXAMPLES = [
    (
        "My suitcase never came out at the belt, I've been waiting one hour, "
        "flight was KQ102 from Nairobi.",
        {"category": "baggage", "sentiment": "negative", "urgency": "normal",
         "entities": {"flight_number": "KQ102"}},
    ),
    (
        "Thank you so much, the ground staff at the gate were so patient with "
        "my elderly mother, I really appreciated it.",
        {"category": "compliment_feedback", "sentiment": "positive", "urgency": "low",
         "entities": {}},
    ),
    (
        "This is the third time my flight ET302 has been cancelled with no "
        "warning, I'm going to miss my connection entirely.",
        {"category": "cancellation", "sentiment": "negative", "urgency": "high",
         "entities": {"flight_number": "ET302"}},
    ),
]


class FeedbackClassifier:
    def __init__(self, api_key: str | None = None, model: str = CLASSIFIER_MODEL):
        self.client = OpenAI(api_key=api_key or OPENAI_API_KEY)
        self.model = model

    def _build_messages(self, transcript: str) -> list[dict]:
        messages: list[dict] = [{"role": "system", "content": _SYSTEM_PROMPT}]
        for example_text, example_json in _FEW_SHOT_EXAMPLES:
            messages.append({"role": "user", "content": example_text})
            messages.append({"role": "assistant", "content": str(example_json)})
        messages.append({"role": "user", "content": transcript})
        return messages

    def classify(self, transcript: str) -> ClassificationResult:
        if not transcript.strip():
            raise ValueError("Cannot classify an empty transcript.")

        completion = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=self._build_messages(transcript),
            response_format=ClassificationResult,
            temperature=0.1,  # low temperature: this is extraction, not creative writing
        )
        result = completion.choices[0].message.parsed
        if result is None:
            raise RuntimeError(
                "Model refused or failed to produce parseable structured output."
            )
        return result
