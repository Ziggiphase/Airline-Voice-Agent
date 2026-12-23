"""
Turns a ClassificationResult into a routed Ticket -- this is the piece that
makes the app "agentic" rather than a transcription tool: voice in, a real
action (a ticket, filed to the correct desk, with an alert if urgent) out.

Backed by SQLite so the demo has a real, inspectable "database" behind it
without needing any external infra -- appropriate for a hackathon prototype,
and the interface (`RouterStore.create_ticket`) is the seam you'd swap for a
real ticketing system (Zendesk, Freshdesk, an internal API) in production.
"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

from config import ROUTING_MAP, URGENT_IF_NEGATIVE
from schemas import ClassificationResult, Ticket

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    reference TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    urgency TEXT NOT NULL,
    department TEXT NOT NULL,
    summary_en TEXT NOT NULL,
    source_transcript TEXT NOT NULL,
    source_language TEXT NOT NULL,
    is_alert INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    entities TEXT NOT NULL DEFAULT '{}'
);
"""


def _make_reference() -> str:
    # Short, demo-friendly reference rather than a raw UUID.
    return f"AF-{uuid.uuid4().hex[:8].upper()}"


class FeedbackRouter:
    """Classification -> routed, persisted Ticket."""

    def __init__(self, db_path: str = "tickets.db"):
        self.db_path = db_path
        db_dir = Path(db_path).parent
        if db_dir != Path(""):
            db_dir.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(_SCHEMA)
            # Databases created before entities were stored lack this column.
            columns = {row[1] for row in conn.execute("PRAGMA table_info(tickets)")}
            if "entities" not in columns:
                conn.execute(
                    "ALTER TABLE tickets ADD COLUMN entities TEXT NOT NULL DEFAULT '{}'"
                )
            conn.commit()

    def route(
        self,
        classification: ClassificationResult,
        source_transcript: str,
        source_language: str,
    ) -> Ticket:
        department = ROUTING_MAP[classification.category]
        is_alert = (
            classification.sentiment == "negative"
            and classification.category in URGENT_IF_NEGATIVE
        ) or classification.urgency == "high"

        ticket = Ticket(
            reference=_make_reference(),
            category=classification.category,
            sentiment=classification.sentiment,
            urgency=classification.urgency,
            department=department,
            summary_en=classification.summary_en,
            source_transcript=source_transcript,
            source_language=source_language,
            is_alert=is_alert,
            entities=classification.entities,
        )
        self._persist(ticket)
        return ticket

    def _persist(self, ticket: Ticket) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """INSERT INTO tickets
                   (reference, category, sentiment, urgency, department,
                    summary_en, source_transcript, source_language, is_alert, created_at,
                    entities)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ticket.reference,
                    ticket.category,
                    ticket.sentiment,
                    ticket.urgency,
                    ticket.department,
                    ticket.summary_en,
                    ticket.source_transcript,
                    ticket.source_language,
                    int(ticket.is_alert),
                    ticket.created_at.isoformat(),
                    ticket.entities.model_dump_json(exclude_none=True),
                ),
            )
            conn.commit()

    def all_tickets(self) -> list[sqlite3.Row]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            return conn.execute(
                "SELECT * FROM tickets ORDER BY created_at DESC"
            ).fetchall()
