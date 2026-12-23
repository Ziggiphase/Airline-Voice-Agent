"""
Common interface every ASR backend implements, so the benchmark runner and
the live pipeline can treat Sahara, Whisper, and the Yoruba specialist model
interchangeably.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from schemas import TranscriptResult


class ASRModel(ABC):
    """Every benchmarked/used ASR backend implements this."""

    #: Human-readable identifier used in benchmark reports and UI labels.
    name: str = "unnamed-model"

    @abstractmethod
    def _transcribe_impl(self, audio_path: str, language_code: str) -> tuple[str, dict]:
        """
        Do the actual transcription work.

        Returns (transcript_text, raw_provider_response).
        Raise on failure — timing/error-wrapping is handled by `transcribe`.
        """
        raise NotImplementedError

    def transcribe(self, audio_path: str, language_code: str) -> TranscriptResult:
        """
        Public entry point. Wraps `_transcribe_impl` with timing and uniform
        error handling so callers never need to try/except per-backend.
        """
        start = time.monotonic()
        try:
            text, raw = self._transcribe_impl(audio_path, language_code)
            elapsed = time.monotonic() - start
            return TranscriptResult(
                model_name=self.name,
                transcript=text,
                language_code=language_code,
                latency_seconds=round(elapsed, 3),
                raw_response=raw,
            )
        except Exception as exc:  # noqa: BLE001 - deliberately broad, see docstring
            elapsed = time.monotonic() - start
            return TranscriptResult(
                model_name=self.name,
                transcript="",
                language_code=language_code,
                latency_seconds=round(elapsed, 3),
                error=f"{type(exc).__name__}: {exc}",
            )
