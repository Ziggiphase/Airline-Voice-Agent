"""
Central configuration for the airline voice-feedback agent.

All secrets are read from environment variables (never hardcoded).
In Colab, set them with:

    import os
    os.environ["INTRON_API_KEY"] = "..."
    os.environ["OPENAI_API_KEY"] = "..."

or use a .env file with python-dotenv (see .env.example).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# Load variables from the .env file into the system environment
load_dotenv()

# ---------------------------------------------------------------------------
# Secrets / endpoints
# ---------------------------------------------------------------------------

INTRON_API_KEY = os.environ.get("INTRON_API_KEY", "")
INTRON_STT_UPLOAD_SYNC_URL = "https://infer.voice.intron.io/file/v1/upload/sync"
INTRON_STT_STATUS_URL = "https://infer.voice.intron.io/file/v1/status/{file_id}"
INTRON_TTS_GENERATE_URL = "https://infer.voice.intron.io/tts/v1/generate"

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
CLASSIFIER_MODEL = os.environ.get("CLASSIFIER_MODEL", "gpt-4o-mini")

# Local/open-source ASR checkpoints used as benchmark comparison points.
# Swap these for whatever you have local weights / access for.
GENERAL_WHISPER_MODEL = os.environ.get("GENERAL_WHISPER_MODEL", "large-v3")
YORUBA_SPECIALIST_MODEL_ID = os.environ.get(
    "YORUBA_SPECIALIST_MODEL_ID", "NCAIR1/Yoruba-ASR"
)


# ---------------------------------------------------------------------------
# Language scope: 3 pairs, 3 countries, 3 airline hubs.
# Codes are Intron STT `use_language_asr_input` values, confirmed against
# https://docs.voice.intron.io/docs/stt/supported-languages
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LanguagePair:
    code: str            # Intron STT / TTS language code
    name: str            # Human-readable name
    country: str
    hub_airport: str
    hub_iata: str


LANGUAGE_PAIRS: dict[str, LanguagePair] = {
    "yo": LanguagePair("yo", "Yoruba", "Nigeria", "Murtala Muhammed International", "LOS"),
    "sw": LanguagePair("sw", "Swahili", "Kenya", "Jomo Kenyatta International", "NBO"),
    "am": LanguagePair("am", "Amharic", "Ethiopia", "Bole International", "ADD"),
}

DEFAULT_LANGUAGE = "yo"  # the one fully-built demo pair


# ---------------------------------------------------------------------------
# Feedback taxonomy (finalized scope for the challenge submission)
# ---------------------------------------------------------------------------

CATEGORIES = [
    "baggage",
    "delay",
    "cancellation",
    "staff_conduct",
    "compliment_feedback",
]

SENTIMENTS = ["positive", "negative", "neutral"]

# Department each category routes to, and the urgency rule used by the router.
ROUTING_MAP: dict[str, str] = {
    "baggage": "Baggage Services Desk",
    "delay": "Flight Operations Desk",
    "cancellation": "Flight Operations Desk",
    "staff_conduct": "Service Quality Team",
    "compliment_feedback": "Customer Recognition Queue",
}

# Categories where a NEGATIVE sentiment should be treated as urgent
# (fires an alert path in the router, on top of the normal ticket).
URGENT_IF_NEGATIVE = {"cancellation", "baggage", "staff_conduct"}


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

@dataclass
class Settings:
    max_audio_seconds: int = 120          # Intron sync endpoint's hard limit
    sahara_poll_interval_s: float = 2.0
    sahara_poll_timeout_s: float = 90.0
    tts_default_voice_gender: str = "female"


SETTINGS = Settings()
