"""Opt-in local metadata and explicit feedback; no question or evidence storage."""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4


def configured_store() -> InteractionStore | None:
    value = os.environ.get("PINAKES_INTERACTION_DB", "").strip()
    return InteractionStore(Path(value)) if value else None


class InteractionStore:
    """SQLite transactions replace Minimal's platform-specific flock writer."""

    def __init__(self, path: Path):
        self.path = path.expanduser().resolve()

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=5)
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS interactions (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                evidence_count INTEGER NOT NULL, citation_count INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY, interaction_id TEXT NOT NULL
                    REFERENCES interactions(id),
                created_at TEXT NOT NULL, useful INTEGER NOT NULL CHECK(useful IN (0,1))
            );
        """)
        return connection

    def record(self, *, evidence_count: int, citation_count: int) -> str:
        if any(type(n) is not int or n < 0 for n in (evidence_count, citation_count)):
            raise ValueError("counts must be nonnegative integers")
        identity = str(uuid4())
        connection = self._connect()
        try:
            with connection:
                connection.execute("INSERT INTO interactions VALUES (?, ?, ?, ?)",
                                   (identity, datetime.now(timezone.utc).isoformat(),
                                    evidence_count, citation_count))
        finally:
            connection.close()
        return identity

    def feedback(self, identity: str, useful: bool) -> None:
        UUID(identity)
        if type(useful) is not bool:
            raise ValueError("useful must be a boolean")
        connection = self._connect()
        try:
            with connection:
                connection.execute("INSERT INTO feedback(interaction_id, created_at, useful) VALUES (?, ?, ?)",
                                   (identity, datetime.now(timezone.utc).isoformat(), int(useful)))
        finally:
            connection.close()
