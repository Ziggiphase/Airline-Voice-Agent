"""
Exercises SaharaASR's request/response handling against a mocked
requests.Session, so we verify the parsing and polling logic without
making real network calls (infer.voice.intron.io isn't reachable from
every environment, and shouldn't be required to run the test suite).
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("INTRON_API_KEY", "test-key")

from asr.sahara import SaharaASR, SaharaSTTError  # noqa: E402


def _tmp_wav() -> str:
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    with open(path, "wb") as f:
        f.write(b"\x00" * 100)  # content is irrelevant; HTTP layer is mocked
    return path


def test_synchronous_200_response_returns_transcript_directly():
    session = MagicMock()
    session.post.return_value = MagicMock(
        status_code=200,
        json=lambda: {
            "data": {
                "file_id": "abc123",
                "processing_status": "FILE_TRANSCRIBED",
                "audio_transcript": "mo fe so fun e nipa my bag",
            },
            "message": "file status found",
            "status": "Ok",
        },
    )

    model = SaharaASR(api_key="test-key", session=session)
    result = model.transcribe(_tmp_wav(), "yo")

    assert result.ok
    assert result.transcript == "mo fe so fun e nipa my bag"
    assert result.model_name == "sahara-v2.5"
    session.post.assert_called_once()


def test_503_response_triggers_polling_until_transcribed():
    session = MagicMock()
    session.post.return_value = MagicMock(
        status_code=503,
        json=lambda: {"data": {"file_id": "xyz789"}, "status": "Ok"},
    )
    # First poll: still processing. Second poll: done.
    session.get.side_effect = [
        MagicMock(
            status_code=200,
            json=lambda: {"data": {"processing_status": "FILE_PROCESSING"}},
            raise_for_status=lambda: None,
        ),
        MagicMock(
            status_code=200,
            json=lambda: {
                "data": {
                    "processing_status": "FILE_TRANSCRIBED",
                    "audio_transcript": "habari dunia",
                }
            },
            raise_for_status=lambda: None,
        ),
    ]

    from config import SETTINGS
    SETTINGS.sahara_poll_interval_s = 0.01  # keep the test fast

    model = SaharaASR(api_key="test-key", session=session)
    result = model.transcribe(_tmp_wav(), "sw")

    assert result.ok
    assert result.transcript == "habari dunia"
    assert session.get.call_count == 2


def test_processing_failure_status_is_surfaced_as_error_not_exception():
    session = MagicMock()
    session.post.return_value = MagicMock(
        status_code=503,
        json=lambda: {"data": {"file_id": "fail1"}, "status": "Ok"},
    )
    session.get.return_value = MagicMock(
        status_code=200,
        json=lambda: {"data": {"processing_status": "FILE_PROCESSING_FAILED"}},
        raise_for_status=lambda: None,
    )

    from config import SETTINGS
    SETTINGS.sahara_poll_interval_s = 0.01

    model = SaharaASR(api_key="test-key", session=session)
    result = model.transcribe(_tmp_wav(), "am")

    # transcribe() wraps _transcribe_impl's exception into a TranscriptResult
    # with .error set, rather than raising -- so callers never need try/except.
    assert not result.ok
    assert "processing failure" in result.error.lower()


def test_missing_api_key_raises_immediately():
    # INTRON_API_KEY is imported by name into asr.sahara at import time
    # (``from config import INTRON_API_KEY``), creating a separate binding.
    # We must patch *that* module-level name — patching config alone isn't
    # enough when a real .env has already been loaded.
    import asr.sahara as _sahara_mod

    saved_env = os.environ.pop("INTRON_API_KEY", None)
    saved_mod = _sahara_mod.INTRON_API_KEY
    try:
        _sahara_mod.INTRON_API_KEY = ""
        with pytest.raises(SaharaSTTError):
            SaharaASR(api_key=None)
    finally:
        _sahara_mod.INTRON_API_KEY = saved_mod
        os.environ["INTRON_API_KEY"] = saved_env or "test-key"


