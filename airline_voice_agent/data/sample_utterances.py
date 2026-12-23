"""
Hand-written example transcripts covering all 5 categories. Useful for:
  - Smoke-testing the classifier/router/responder chain without audio
  - A starting script for your DLI volunteer recording session -- read
    these aloud (or a natural code-switched version of them) into a
    recorder for real audio samples.

Not a replacement for AfriSwitch or real recordings in the ASR benchmark --
these are text only, for the agentic layer.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ScriptedUtterance:
    category: str
    expected_sentiment: str
    english_gloss: str  # write your own code-switched version from this for recording


SCRIPTED_UTTERANCES: list[ScriptedUtterance] = [
    ScriptedUtterance(
        "baggage", "negative",
        "My suitcase didn't arrive on the belt. Flight was AW214 from Lagos, "
        "I've been waiting for over an hour.",
    ),
    ScriptedUtterance(
        "delay", "negative",
        "My flight AW558 has been delayed three hours and nobody has told us why.",
    ),
    ScriptedUtterance(
        "cancellation", "negative",
        "My flight to Addis was just cancelled and I'm going to miss my connecting "
        "flight tomorrow morning, I need help rebooking urgently.",
    ),
    ScriptedUtterance(
        "staff_conduct", "negative",
        "The check-in agent was very rude to me and refused to explain the extra "
        "baggage charge.",
    ),
    ScriptedUtterance(
        "staff_conduct", "positive",
        "The cabin crew on my flight this morning were wonderful, especially "
        "the woman who helped me with my elderly father.",
    ),
    ScriptedUtterance(
        "compliment_feedback", "positive",
        "I just wanted to say the new boarding process was so much faster than "
        "last time, well done.",
    ),
    ScriptedUtterance(
        "compliment_feedback", "negative",
        "The food options at the gate were very limited for a 3-hour layover, "
        "you should really add more choices.",
    ),
]
