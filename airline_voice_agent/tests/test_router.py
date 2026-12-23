import json
import os
import sqlite3
import tempfile
from contextlib import closing

from agent.router import FeedbackRouter
from schemas import ClassificationResult


def _tmp_router() -> FeedbackRouter:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.remove(path)  # let sqlite create it fresh
    return FeedbackRouter(db_path=path)


def test_routes_baggage_to_baggage_desk():
    router = _tmp_router()
    classification = ClassificationResult(
        category="baggage", sentiment="negative", urgency="normal",
        summary_en="Lost baggage complaint.",
    )
    ticket = router.route(classification, "my bag is lost", "yo")
    assert ticket.department == "Baggage Services Desk"
    assert ticket.reference.startswith("AF-")


def test_negative_cancellation_is_flagged_as_alert():
    router = _tmp_router()
    classification = ClassificationResult(
        category="cancellation", sentiment="negative", urgency="normal",
        summary_en="Flight cancelled, missed connection.",
    )
    ticket = router.route(classification, "my flight was cancelled", "am")
    assert ticket.is_alert is True


def test_positive_compliment_is_not_flagged_as_alert():
    router = _tmp_router()
    classification = ClassificationResult(
        category="compliment_feedback", sentiment="positive", urgency="low",
        summary_en="Praise for cabin crew.",
    )
    ticket = router.route(classification, "the crew were great", "sw")
    assert ticket.is_alert is False
    assert ticket.department == "Customer Recognition Queue"


def test_high_urgency_flag_forces_alert_even_if_not_in_urgent_category_set():
    router = _tmp_router()
    classification = ClassificationResult(
        category="compliment_feedback", sentiment="neutral", urgency="high",
        summary_en="Unusual case flagged high urgency by the classifier.",
    )
    ticket = router.route(classification, "something urgent", "yo")
    assert ticket.is_alert is True


def test_tickets_are_persisted_and_listable():
    router = _tmp_router()
    classification = ClassificationResult(
        category="delay", sentiment="negative", urgency="normal",
        summary_en="Flight delayed.",
    )
    router.route(classification, "my flight is delayed", "yo")
    router.route(classification, "my flight is delayed again", "sw")
    assert len(router.all_tickets()) == 2


def test_entities_are_kept_on_the_ticket_and_persisted():
    router = _tmp_router()
    classification = ClassificationResult(
        category="baggage", sentiment="negative", summary_en="Lost bag.",
        entities={"flight_number": "KQ102"},
    )
    ticket = router.route(classification, "my bag from KQ102 is lost", "sw")
    assert ticket.entities.flight_number == "KQ102"
    assert json.loads(router.all_tickets()[0]["entities"]) == {"flight_number": "KQ102"}


def test_database_without_entities_column_is_upgraded(tmp_path):
    path = str(tmp_path / "old.db")
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "CREATE TABLE tickets (reference TEXT PRIMARY KEY, category TEXT, "
            "sentiment TEXT, urgency TEXT, department TEXT, summary_en TEXT, "
            "source_transcript TEXT, source_language TEXT, is_alert INTEGER, "
            "created_at TEXT)"
        )
        conn.execute("INSERT INTO tickets (reference, created_at) VALUES ('AF-OLD', '2026')")
        conn.commit()
    router = FeedbackRouter(db_path=path)
    classification = ClassificationResult(
        category="delay", sentiment="negative", summary_en="Flight delayed.",
    )
    router.route(classification, "delayed", "yo")
    assert len(router.all_tickets()) == 2
