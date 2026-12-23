"""
Loads AfriSwitch benchmark dataset samples into the ``list[BenchmarkSample]``
format expected by :func:`benchmark.runner.run_benchmark`.

AfriSwitch is a HuggingFace ``datasets`` dataset
(``intronhealth/AfriSwitch``) distributed as parquet with embedded audio.
Each language pair is a separate *config* named by the full language name
(e.g. ``"yoruba"``, ``"swahili"``, ``"amharic"``).

Schema per row (from the parquet features)::

    audio              Audio(sampling_rate=16000)
    language           str    — full language name
    filename           str    — original source filename
    transcription      str    — human reference transcript
    transcription_tagged  str — transcript with code-switch tags
    cmi                float  — Code-Mixing Index
    num_switch_points  int    — number of code-switch points
    duration           float  — clip duration in seconds

This loader streams the dataset (no full download needed), extracts each
clip's audio bytes to a WAV file on disk so our ASR backends (which expect
file paths) can read them, and returns one ``BenchmarkSample`` per clip.

Heavy dependency (``datasets``) is imported lazily inside the function so
that importing this module for tests doesn't require the library.
"""

from __future__ import annotations

import logging
import os
import struct
import tempfile
from pathlib import Path

from benchmark.runner import BenchmarkSample

logger = logging.getLogger(__name__)

# Maps our ISO 639-1 language codes (used everywhere in config.py /
# LANGUAGE_PAIRS) to the AfriSwitch HuggingFace config names.
_CODE_TO_CONFIG: dict[str, str] = {
    "yo": "yoruba",
    "sw": "swahili",
    "am": "amharic",
}


def load_afriswitch_samples(
    language_pairs: list[str],
    *,
    output_dir: str | None = None,
    max_samples_per_pair: int | None = None,
) -> list[BenchmarkSample]:
    """Load AfriSwitch samples for the requested language pairs.

    Audio is extracted to WAV files on disk so file-path-based ASR backends
    can consume them.

    Parameters
    ----------
    language_pairs:
        ISO 639-1 codes of the pairs to load (subset of
        ``{"yo", "sw", "am"}``).
    output_dir:
        Directory to write extracted WAV files into.  A subdirectory per
        language pair is created automatically.  If ``None``, a temporary
        directory is used (caller is responsible for cleanup).
    max_samples_per_pair:
        If set, load at most this many samples per language pair.  Useful
        for quick smoke tests without processing the full dataset.

    Returns
    -------
    list[BenchmarkSample]
        One entry per audio clip, ordered by language pair then by dataset
        row order.

    Raises
    ------
    ValueError
        If a language code has no AfriSwitch config mapping.
    ImportError
        If the ``datasets`` library is not installed.
    """
    # Lazy import: datasets + pyarrow are heavy; don't require them just
    # to import this module (keeps tests fast).
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' library is required to load AfriSwitch. "
            "Install it with: pip install datasets"
        ) from exc

    # Validate language codes up front.
    for code in language_pairs:
        if code not in _CODE_TO_CONFIG:
            raise ValueError(
                f"No AfriSwitch config for language code '{code}'. "
                f"Known: {list(_CODE_TO_CONFIG)}"
            )

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="afriswitch_")
        logger.info("No output_dir specified; using temp dir: %s", output_dir)

    samples: list[BenchmarkSample] = []

    for code in language_pairs:
        config_name = _CODE_TO_CONFIG[code]
        pair_dir = os.path.join(output_dir, code)
        os.makedirs(pair_dir, exist_ok=True)

        logger.info("Loading AfriSwitch config '%s' (code '%s')...", config_name, code)

        ds = load_dataset(
            "intronhealth/AfriSwitch",
            config_name,
            split="test",
            streaming=True,
            trust_remote_code=False,
        )

        count = 0
        for idx, row in enumerate(ds):
            if max_samples_per_pair is not None and count >= max_samples_per_pair:
                break

            audio_data = row["audio"]
            transcription = row.get("transcription", "")
            filename = row.get("filename", f"{code}_{idx:04d}")

            # Extract audio to a WAV file on disk.
            stem = Path(filename).stem
            wav_path = os.path.join(pair_dir, f"{stem}.wav")
            _save_audio_to_wav(audio_data, wav_path)

            sample_id = f"{code}_{stem}"
            reference = transcription.strip() if transcription else None

            samples.append(
                BenchmarkSample(
                    sample_id=sample_id,
                    language_pair=code,
                    audio_path=wav_path,
                    reference_transcript=reference,
                )
            )
            count += 1

        logger.info(
            "Loaded %d samples for '%s' (%s)", count, code, config_name,
        )

    return samples


def _save_audio_to_wav(audio_data: dict, wav_path: str) -> None:
    """Write a HuggingFace audio dict to a 16-bit PCM WAV file.

    The ``audio_data`` dict has keys ``array`` (numpy float32 array) and
    ``sampling_rate`` (int).  We write a standard WAV header + PCM16 data
    so any ASR backend can read the file without extra dependencies.
    """
    import numpy as np

    array = audio_data["array"]
    sr = audio_data["sampling_rate"]

    # Convert float32 [-1, 1] to int16.
    if isinstance(array, np.ndarray):
        pcm = np.clip(array, -1.0, 1.0)
        pcm = (pcm * 32767).astype(np.int16)
    else:
        # Fallback for list input
        pcm = np.array(array, dtype=np.float32)
        pcm = np.clip(pcm, -1.0, 1.0)
        pcm = (pcm * 32767).astype(np.int16)

    raw_bytes = pcm.tobytes()
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sr * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    data_size = len(raw_bytes)

    with open(wav_path, "wb") as f:
        # RIFF header
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_size))
        f.write(b"WAVE")
        # fmt chunk
        f.write(b"fmt ")
        f.write(struct.pack("<I", 16))  # chunk size
        f.write(struct.pack("<H", 1))   # PCM format
        f.write(struct.pack("<H", num_channels))
        f.write(struct.pack("<I", sr))
        f.write(struct.pack("<I", byte_rate))
        f.write(struct.pack("<H", block_align))
        f.write(struct.pack("<H", bits_per_sample))
        # data chunk
        f.write(b"data")
        f.write(struct.pack("<I", data_size))
        f.write(raw_bytes)
