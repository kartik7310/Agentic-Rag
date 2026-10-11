import json
import psycopg
from datetime import datetime, timezone
from app.core.config import get_settings
settings = get_settings()

def init_db()->None:
     with psycopg.connect(settings.DB_URL) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS query_audit (
                id BIGSERIAL PRIMARY KEY,
                created_at TIMESTAMPTZ NOT NULL,
                question TEXT NOT NULL,
                source_used TEXT NOT NULL,
                trace_json JSONB NOT NULL
            )
            """
        )

def write_audit(question:str,source_used:str,trace:list[str])->None:
    with psycopg.connect(settings.DB_URL) as con:
        con.execute(
            """
            INSERT INTO query_audit (created_at,question,source_used,trace_json)
            VALUES (%s,%s,%s,%s)
            """,
            (datetime.now(timezone.utc),question,source_used,json.dumps(trace))
        )