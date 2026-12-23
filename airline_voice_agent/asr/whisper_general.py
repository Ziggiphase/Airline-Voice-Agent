"""
General-purpose multilingual baseline model, using faster-whisper (CTranslate2
Whisper) rather than the raw HF pipeline — meaningfully faster on both CPU
and GPU, which matters when you're benchmarking many clips against a deadline.

This is the "global, off-the-shelf" comparison point in the required
3-model benchmark: Sahara vs. this vs. the Yoruba specialist model.
"""

from __future__ import annotations

from asr.base import ASRModel
from config import GENERAL_WHISPER_MODEL

# faster-whisper's language codes are plain ISO-639-1, same as Intron's,
# so no translation table is needed between the two.
_SUPPORTED = {"yo", "sw", "am", "en"}


class WhisperGeneralASR(ASRModel):
    name = f"whisper-{GENERAL_WHISPER_MODEL}"

    def __init__(self, model_size: str = GENERAL_WHISPER_MODEL, device: str = "auto",
                 compute_type: str = "auto"):
        # Imported lazily so the rest of the package doesn't require
        # faster-whisper + a downloaded model just to be imported (e.g. for
        # unit tests that only touch the router/classifier).
        from faster_whisper import WhisperModel

        self.model_size = model_size
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def _transcribe_impl(self, audio_path: str, language_code: str) -> tuple[str, dict]:
        # Use None for auto-detection if the language isn't in faster-whisper's
        # supported set — this is itself a useful benchmark data point.
        effective_language: str | None = language_code if language_code in _SUPPORTED else None

        segments, info = self._model.transcribe(
            audio_path,
            language=effective_language,
            beam_size=5,
            vad_filter=True,  # trims dead air, common in phone/kiosk recordings
        )
        segments = list(segments)
        text = " ".join(seg.text.strip() for seg in segments)
        raw = {
            "detected_language": info.language,
            "language_probability": info.language_probability,
            "num_segments": len(segments),
        }
        return text.strip(), raw
