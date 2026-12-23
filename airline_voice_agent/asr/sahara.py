"""
Client for Intron's Sahara Speech-to-Text API.

Built directly against the published docs:
  https://docs.voice.intron.io/docs/stt/file-upload-sync
  https://docs.voice.intron.io/docs/stt/file-status
  https://docs.voice.intron.io/docs/stt/supported-languages

Endpoint behaviour worth knowing:
  - POST /file/v1/upload/sync blocks and returns the transcript directly
    when the file finishes inside ~120s (`FILE_TRANSCRIBED`).
  - If it doesn't finish in time it returns HTTP 503 with a `file_id`; you
    then poll GET /file/v1/status/{file_id} until `processing_status` is
    terminal (`FILE_TRANSCRIBED` or `FILE_PROCESSING_FAILED`).
  - The sync endpoint only accepts clips <= 120 seconds, which is fine for
    single feedback utterances but worth asserting on up front.
"""

from __future__ import annotations

import time

import requests

from asr.base import ASRModel
from config import (
    INTRON_API_KEY,
    INTRON_STT_STATUS_URL,
    INTRON_STT_UPLOAD_SYNC_URL,
    SETTINGS,
)

_TERMINAL_STATUSES = {"FILE_TRANSCRIBED", "FILE_PROCESSING_FAILED"}


class SaharaSTTError(RuntimeError):
    """Raised for any non-recoverable Sahara STT failure."""


class SaharaASR(ASRModel):
    name = "sahara-v2.5"

    def __init__(self, api_key: str | None = None, session: requests.Session | None = None):
        self.api_key = api_key or INTRON_API_KEY
        if not self.api_key:
            raise SaharaSTTError(
                "No Intron API key found. Set INTRON_API_KEY as an env var "
                "or pass api_key= explicitly."
            )
        # A shared session gives us connection pooling across many benchmark calls.
        self.session = session or requests.Session()

    @property
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"}

    def _transcribe_impl(self, audio_path: str, language_code: str) -> tuple[str, dict]:
        data = {
            "audio_file_name": audio_path.rsplit("/", 1)[-1],
            "use_language_asr_input": language_code,
        }
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                with open(audio_path, "rb") as f:
                    files = {"audio_file_blob": (audio_path, f)}
                    resp = self.session.post(
                        INTRON_STT_UPLOAD_SYNC_URL,
                        headers=self._headers,
                        data=data,
                        files=files,
                        timeout=SETTINGS.sahara_poll_timeout_s + 10,
                    )
                break  # Success, exit the retry loop
            except requests.exceptions.ConnectionError as e:
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                raise SaharaSTTError(f"Network error during ASR upload: {e}") from e

        if resp.status_code == 200:
            payload = resp.json()
            return payload["data"]["audio_transcript"], payload

        if resp.status_code == 503:
            # File is still processing; the response carries a file_id to poll.
            payload = resp.json()
            file_id = payload.get("data", {}).get("file_id")
            if not file_id:
                raise SaharaSTTError(f"503 with no file_id to poll: {payload}")
            return self._poll_until_done(file_id)

        raise SaharaSTTError(
            f"Sahara STT returned HTTP {resp.status_code}: {resp.text[:500]}"
        )

    def _poll_until_done(self, file_id: str) -> tuple[str, dict]:
        deadline = time.monotonic() + SETTINGS.sahara_poll_timeout_s
        status_url = INTRON_STT_STATUS_URL.format(file_id=file_id)

        while time.monotonic() < deadline:
            time.sleep(SETTINGS.sahara_poll_interval_s)
            resp = self.session.get(status_url, headers=self._headers, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            status = payload.get("data", {}).get("processing_status")

            if status == "FILE_TRANSCRIBED":
                return payload["data"]["audio_transcript"], payload
            if status == "FILE_PROCESSING_FAILED":
                raise SaharaSTTError(f"Sahara reported processing failure: {payload}")
            # else: FILE_QUEUED / FILE_PENDING / FILE_PROCESSING -> keep polling

        raise SaharaSTTError(
            f"Timed out after {SETTINGS.sahara_poll_timeout_s}s waiting on file_id={file_id}"
        )
