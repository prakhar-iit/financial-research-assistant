"""SessionFactory adapter: the Agents SDK's built-in SQLiteSession."""

from __future__ import annotations

from pathlib import Path

from agents import Session, SQLiteSession


class SQLiteSessionFactory:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path

    def get_session(self, conversation_id: str) -> Session:
        return SQLiteSession(conversation_id, self._db_path)
