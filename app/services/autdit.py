import json
import sqlite3
import logging
from datetime import datetime, timezone
from pathlib import Path
from app.core.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)

def init_db() -> None:
    db_path = Path(settings.AUDIT_DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS query_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                question TEXT NOT NULL,
                source_used TEXT NOT NULL,
                trace_json TEXT NOT NULL
            )
            """
        )

def write_audit(question: str, source_used: str, trace: list[str]) -> None:
    try:
        init_db()
        with sqlite3.connect(str(settings.AUDIT_DB_PATH)) as con:
            con.execute(
                """
                INSERT INTO query_audit (created_at, question, source_used, trace_json)
                VALUES (?, ?, ?, ?)
                """,
                (datetime.now(timezone.utc).isoformat(), question, source_used, json.dumps(trace))
            )
    except Exception as exc:
        logger.warning(f"Failed to write query audit: {exc}")