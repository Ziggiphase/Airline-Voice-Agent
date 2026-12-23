"""
Two scoring methods, used together because neither is sufficient alone for
code-switched audio:

  1. WER/CER (via `jiwer`) -- standard, comparable to other published
     benchmarks (including Intron's own), but breaks down as a signal when
     the reference and hypothesis are correct in *different* languages for
     the same switched segment (e.g. one model transliterates a Yoruba word
     the reference wrote in English gloss). Word-level edit distance
     penalizes that even when the meaning is intact.

  2. LLM-judged "meaning preserved" (1-5) -- catches the case above, at the
     cost of being a proxy metric rather than a standardized one. Report
     both, and say why in the write-up; that's a "benchmark design" point,
     not a weakness to hide.
"""

from __future__ import annotations

import json

import jiwer
from openai import OpenAI

from config import CLASSIFIER_MODEL, OPENAI_API_KEY

_TRANSFORM = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.RemovePunctuation(),
        jiwer.ReduceToListOfListOfWords(),
    ]
)

_CER_TRANSFORM = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.RemovePunctuation(),
        jiwer.ReduceToListOfListOfChars(),
    ]
)


def compute_wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    """Returns (wer, cer) as fractions (0.0 = perfect, can exceed 1.0)."""
    if not reference.strip():
        raise ValueError("Empty reference transcript -- cannot compute WER/CER.")
    wer = jiwer.wer(
        reference, hypothesis, reference_transform=_TRANSFORM, hypothesis_transform=_TRANSFORM
    )
    cer = jiwer.cer(
        reference,
        hypothesis,
        reference_transform=_CER_TRANSFORM,
        hypothesis_transform=_CER_TRANSFORM,
    )
    return wer, cer


_JUDGE_SYSTEM_PROMPT = """\
You score how well a speech-to-text HYPOTHESIS preserves the meaning of a
REFERENCE transcript of the same code-switched audio, on a 1-5 scale:

5 = meaning fully preserved, wording may differ
4 = meaning preserved, minor detail lost or garbled
3 = partially preserved -- main topic right, key detail wrong/missing
2 = mostly wrong -- only fragments of meaning survive
1 = unrelated or unintelligible

Respond with ONLY a JSON object: {"score": <int 1-5>, "reason": "<one short phrase>"}
"""


class MeaningJudge:
    """LLM-as-judge for cases where WER/CER alone is misleading."""

    def __init__(self, api_key: str | None = None, model: str = CLASSIFIER_MODEL):
        self.client = OpenAI(api_key=api_key or OPENAI_API_KEY)
        self.model = model

    def score(self, reference: str, hypothesis: str) -> tuple[float, str]:
        if not hypothesis.strip():
            return 1.0, "empty hypothesis"

        completion = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"REFERENCE: {reference}\nHYPOTHESIS: {hypothesis}",
                },
            ],
        )
        payload = json.loads(completion.choices[0].message.content)
        return float(payload["score"]), payload.get("reason", "")
