"""
Client for Intron's Sahara TTS API, used for the spoken confirmation that
closes the loop with the traveler ("I've logged your baggage complaint...").

Built against:
  https://docs.voice.intron.io/docs/tts/tts-generate
  https://docs.voice.intron.io/docs/tts/supported-languages-and-accents

Note: `voice_accent` is required and is validated server-side against
`voice_language` (e.g. a Swahili accent isn't valid for every language) --
check the supported-languages-and-accents page for the exact accent string
per language before wiring up all 3 pairs.
"""

from __future__ import annotations

import requests

from config import INTRON_API_KEY, INTRON_TTS_GENERATE_URL, SETTINGS


class SaharaTTSError(RuntimeError):
    pass


class SaharaTTS:
    def __init__(self, api_key: str | None = None, session: requests.Session | None = None):
        self.api_key = api_key or INTRON_API_KEY
        if not self.api_key:
            raise SaharaTTSError("No Intron API key found. Set INTRON_API_KEY.")
        self.session = session or requests.Session()

    def synthesize(
        self,
        text: str,
        voice_language: str,
        voice_accent: str,
        voice_gender: str = SETTINGS.tts_default_voice_gender,
        output_audio_format: str = "wav",
    ) -> str:
        """
        Returns a URL to the generated audio file (`audio_path` in the
        response). Download it yourself if you need local bytes, e.g. for
        embedding directly in a Gradio `gr.Audio` component.
        """
        if len(text) > 4096:
            raise SaharaTTSError(
                f"Text is {len(text)} chars; Sahara TTS caps at 4096."
            )

        resp = self.session.post(
            INTRON_TTS_GENERATE_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "text": text,
                "voice_language": voice_language,
                "voice_accent": voice_accent,
                "voice_gender": voice_gender,
                "output_audio_format": output_audio_format,
            },
            timeout=130,  # endpoint's own timeout is 120s
        )

        if resp.status_code != 200:
            raise SaharaTTSError(
                f"Sahara TTS returned HTTP {resp.status_code}: {resp.text[:500]}"
            )

        payload = resp.json()
        return payload["data"]["audio_path"]
