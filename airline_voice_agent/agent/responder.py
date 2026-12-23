"""
Builds the confirmation sentence spoken back to the traveler.

Deliberately template-based rather than LLM-generated: it's faster, it's
free, and it can't hallucinate a wrong reference number or department under
time pressure. The one branch point that matters -- positive vs. negative
sentiment on the compliment/feedback category -- is handled explicitly here
per the challenge's "should know if feedback is good or bad and respond
accordingly" requirement.
"""

from __future__ import annotations

from schemas import Ticket

_TEMPLATES = {
    # category -> {sentiment: template}
    "compliment_feedback": {
        "positive": (
            "Thank you so much for the kind words! I've forwarded your "
            "compliment to {department} so the team can be recognized. "
            "Reference: {reference}."
        ),
        "negative": (
            "Thank you for taking the time to share this feedback. I've "
            "logged it for {department} to review. Reference: {reference}."
        ),
        "neutral": (
            "Thanks for the feedback -- I've logged it for {department}. "
            "Reference: {reference}."
        ),
    },
    "_default": (
        "I'm sorry about the trouble with your {category_label}. I've "
        "logged this and forwarded it to {department}. "
        "Reference: {reference}."
    ),
    "_default_alert": (
        "I'm sorry about the trouble with your {category_label} -- I've "
        "flagged this as urgent and forwarded it to {department} right "
        "away. Reference: {reference}."
    ),
}

_CATEGORY_LABELS = {
    "baggage": "baggage issue",
    "delay": "flight delay",
    "cancellation": "flight cancellation",
    "staff_conduct": "experience with our staff",
}


def build_confirmation(ticket: Ticket) -> str:
    if ticket.category == "compliment_feedback":
        template = _TEMPLATES["compliment_feedback"][ticket.sentiment]
        return template.format(department=ticket.department, reference=ticket.reference)

    template = _TEMPLATES["_default_alert"] if ticket.is_alert else _TEMPLATES["_default"]
    return template.format(
        category_label=_CATEGORY_LABELS.get(ticket.category, ticket.category),
        department=ticket.department,
        reference=ticket.reference,
    )
