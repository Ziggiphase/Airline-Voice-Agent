"""
Tests for :mod:`benchmark.afriswitch_loader`.

Mocks ``datasets.load_dataset`` so no real download or HuggingFace auth is
needed.  Validates the loader's mapping, filtering, audio extraction, and
error handling using synthetic in-memory data.
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from benchmark.afriswitch_loader import (
    _CODE_TO_CONFIG,
    _save_audio_to_wav,
    load_afriswitch_samples,
)


# ---------------------------------------------------------------------------
# Helpers: build fake HuggingFace dataset rows
# ---------------------------------------------------------------------------

def _fake_audio(duration_s: float = 0.1, sr: int = 16000) -> dict:
    """Create a minimal HuggingFace-style audio dict (decoded)."""
    n_samples = int(sr * duration_s)
    return {
        "array": np.zeros(n_samples, dtype=np.float32),
        "sampling_rate": sr,
    }


def _fake_row(language: str, filename: str, transcription: str) -> dict:
    return {
        "audio": _fake_audio(),
        "language": language,
        "filename": filename,
        "transcription": transcription,
        "transcription_tagged": transcription,
        "cmi": 0.5,
        "num_switch_points": 2,
        "duration": 0.1,
    }


def _make_fake_dataset(rows: list[dict]) -> MagicMock:
    """Return a mock that behaves like an iterable HF dataset."""
    ds = MagicMock()
    ds.__iter__ = lambda self: iter(rows)
    return ds


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@patch("datasets.load_dataset")
def test_loads_correct_number_of_samples(mock_load):
    mock_load.return_value = _make_fake_dataset([
        _fake_row("yoruba", "yo_001.wav", "ẹ kú ilé"),
        _fake_row("yoruba", "yo_002.wav", "mo fẹ́ sọ fún ẹ"),
    ])

    with tempfile.TemporaryDirectory() as tmp:
        samples = load_afriswitch_samples(["yo"], output_dir=tmp)
        assert len(samples) == 2


@patch("datasets.load_dataset")
def test_sample_fields_are_populated(mock_load):
    mock_load.return_value = _make_fake_dataset([
        _fake_row("yoruba", "yo_001.wav", "mo fẹ́ sọ fún ẹ nipa my bag"),
    ])

    with tempfile.TemporaryDirectory() as tmp:
        samples = load_afriswitch_samples(["yo"], output_dir=tmp)
        first = samples[0]

        assert first.sample_id == "yo_yo_001"
        assert first.language_pair == "yo"
        assert first.audio_path.endswith(".wav")
        assert os.path.isfile(first.audio_path)
        assert first.reference_transcript == "mo fẹ́ sọ fún ẹ nipa my bag"


@patch("datasets.load_dataset")
def test_empty_transcript_becomes_none(mock_load):
    mock_load.return_value = _make_fake_dataset([
        _fake_row("swahili", "sw_001.wav", ""),
    ])

    with tempfile.TemporaryDirectory() as tmp:
        samples = load_afriswitch_samples(["sw"], output_dir=tmp)
        assert samples[0].reference_transcript is None


@patch("datasets.load_dataset")
def test_max_samples_per_pair_limits_output(mock_load):
    mock_load.return_value = _make_fake_dataset([
        _fake_row("yoruba", f"yo_{i:03d}.wav", f"text {i}")
        for i in range(20)
    ])

    with tempfile.TemporaryDirectory() as tmp:
        samples = load_afriswitch_samples(
            ["yo"], output_dir=tmp, max_samples_per_pair=5,
        )
        assert len(samples) == 5


@patch("datasets.load_dataset")
def test_multiple_pairs_loaded_in_order(mock_load):
    def side_effect(repo, config_name, **kwargs):
        if config_name == "yoruba":
            return _make_fake_dataset([
                _fake_row("yoruba", "yo_001.wav", "yoruba text"),
            ])
        elif config_name == "amharic":
            return _make_fake_dataset([
                _fake_row("amharic", "am_001.wav", "amharic text"),
            ])
        raise ValueError(f"Unexpected config: {config_name}")

    mock_load.side_effect = side_effect

    with tempfile.TemporaryDirectory() as tmp:
        samples = load_afriswitch_samples(["yo", "am"], output_dir=tmp)
        assert len(samples) == 2
        assert samples[0].language_pair == "yo"
        assert samples[1].language_pair == "am"


@patch("datasets.load_dataset")
def test_load_dataset_called_with_correct_config(mock_load):
    mock_load.return_value = _make_fake_dataset([])

    with tempfile.TemporaryDirectory() as tmp:
        load_afriswitch_samples(["sw"], output_dir=tmp)

    mock_load.assert_called_once_with(
        "intronhealth/AfriSwitch",
        "swahili",
        split="test",
        streaming=True,
        trust_remote_code=False,
    )


def test_unknown_language_code_raises_value_error():
    with pytest.raises(ValueError, match="No AfriSwitch config"):
        load_afriswitch_samples(["xx"])


def test_save_audio_to_wav_creates_valid_file():
    """Verify _save_audio_to_wav writes a file with a valid RIFF/WAV header."""
    audio = _fake_audio(duration_s=0.05, sr=16000)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test.wav")
        _save_audio_to_wav(audio, path)

        assert os.path.isfile(path)
        with open(path, "rb") as f:
            header = f.read(4)
            assert header == b"RIFF"
            f.seek(8)
            assert f.read(4) == b"WAVE"

        # File should be > 44 bytes (header) + audio data
        assert os.path.getsize(path) > 44


def test_code_to_config_covers_all_three_pairs():
    assert set(_CODE_TO_CONFIG.keys()) == {"yo", "sw", "am"}
    assert _CODE_TO_CONFIG["yo"] == "yoruba"
    assert _CODE_TO_CONFIG["sw"] == "swahili"
    assert _CODE_TO_CONFIG["am"] == "amharic"
