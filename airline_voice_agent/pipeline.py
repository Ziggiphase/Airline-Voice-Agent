"""
Wires the whole agentic flow together: audio in, spoken confirmation +
routed ticket out. This is what `app_gradio.py` calls, and what your demo
video should show end-to-end.

Model selection strategy for the live demo (as distinct from the offline
benchmark): rather than running all 3 benchmarked models on every live
request, we transcribe once with Sahara (the production candidate) and
treat the benchmark's other two models as *comparison-only*, run offline in
`benchmark/runner.py`. Running 3 models per live request would triple
latency for no user-facing benefit -- the benchmark's job is to justify
*which* model the live pipeline should trust, not to run all three forever.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from agent.classifier import FeedbackClassifier
from agent.responder import build_confirmation
from agent.router import FeedbackRouter
from asr.base import ASRModel
from config import LANGUAGE_PAIRS
from schemas import ClassificationResult, Ticket, TranscriptResult
from tts.sahara_tts import SaharaTTS, SaharaTTSError

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    transcript: TranscriptResult
    classification: ClassificationResult
    ticket: Ticket
    confirmation_text: str
    confirmation_audio_url: str | None = None


class AirlineVoiceAgent:
    def __init__(
        self,
        asr_model: ASRModel,
        classifier: FeedbackClassifier | None = None,
        router: FeedbackRouter | None = None,
        tts: SaharaTTS | None = None,
        speak_confirmation: bool = True,
    ):
        self.asr_model = asr_model
        self.classifier = classifier or FeedbackClassifier()
        self.router = router or FeedbackRouter()
        self.tts = tts if tts is not None else (SaharaTTS() if speak_confirmation else None)

    def handle(self, audio_path: str, language_code: str) -> PipelineResult:
        if language_code not in LANGUAGE_PAIRS:
            raise ValueError(
                f"Unsupported language '{language_code}'. "
                f"Supported: {list(LANGUAGE_PAIRS)}"
            )

        transcript = self.asr_model.transcribe(audio_path, language_code)
        if not transcript.ok:
            raise RuntimeError(f"ASR failed: {transcript.error}")
        if not transcript.transcript.strip():
            raise RuntimeError("ASR returned an empty transcript.")

        classification = self.classifier.classify(transcript.transcript)
        ticket = self.router.route(classification, transcript.transcript, language_code)
        confirmation_text = build_confirmation(ticket)

        confirmation_audio_url = None
        if self.tts is not None:
            try:
                confirmation_audio_url = self.tts.synthesize(
                    text=confirmation_text,
                    voice_language=language_code,
                    voice_accent=LANGUAGE_PAIRS[language_code].name.lower(),
                )
            except SaharaTTSError:
                logger.warning(
                    "TTS synthesis failed; returning result without audio.",
                    exc_info=True,
                )

        return PipelineResult(
            transcript=transcript,
            classification=classification,
            ticket=ticket,
            confirmation_text=confirmation_text,
            confirmation_audio_url=confirmation_audio_url,
        )
