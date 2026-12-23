from datetime import datetime, timezone

from agent.responder import build_confirmation
from schemas import Ticket


def _ticket(**overrides) -> Ticket:
    base = dict(
        reference="AF-TEST1234",
        category="compliment_feedback",
        sentiment="positive",
        urgency="low",
        department="Customer Recognition Queue",
        summary_en="Nice compliment.",
        source_transcript="thank you so much",
        source_language="yo",
        is_alert=False,
        created_at=datetime.now(timezone.utc),
    )
    base.update(overrides)
    return Ticket(**base)


def test_positive_compliment_gets_thankful_tone():
    text = build_confirmation(_ticket())
    assert "Thank you" in text
    assert "AF-TEST1234" in text
    assert "Customer Recognition Queue" in text


def test_negative_feedback_under_compliment_category_is_not_falsely_thankful():
    ticket = _ticket(
        sentiment="negative",
        summary_en="Limited food options at the gate.",
    )
    text = build_confirmation(ticket)
    assert "compliment" not in text.lower()
    assert "logged it for" in text


def test_alert_ticket_uses_urgent_template():
    ticket = _ticket(
        category="cancellation",
        sentiment="negative",
        department="Flight Operations Desk",
        is_alert=True,
    )
    text = build_confirmation(ticket)
    assert "flagged this as urgent" in text
    assert "flight cancellation" in text


def test_non_alert_baggage_uses_standard_template():
    ticket = _ticket(
        category="baggage",
        sentiment="negative",
        department="Baggage Services Desk",
        is_alert=False,
    )
    text = build_confirmation(ticket)
    assert "flagged this as urgent" not in text
    assert "baggage issue" in text
