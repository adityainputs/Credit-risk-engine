import os
from typing import Optional

import psycopg
from psycopg.types.json import Jsonb

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS predictions_log (
    request_id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    payload JSONB NOT NULL,
    default_probability DOUBLE PRECISION NOT NULL,
    risk_tier VARCHAR(16) NOT NULL,
    decision VARCHAR(32) NOT NULL,
    threshold_used DOUBLE PRECISION NOT NULL,
    top_risk_drivers JSONB NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    actual_default SMALLINT CHECK (actual_default IN (0, 1)),
    feedback_notes TEXT,
    feedback_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_predictions_log_created_at
    ON predictions_log (created_at DESC);
"""


def get_database_url() -> str:
    return os.getenv("DATABASE_URL", "").strip()


def init_db() -> bool:
    db_url = get_database_url()
    if not db_url:
        return False
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(CREATE_TABLE_SQL)
    return True


def check_db_connection() -> bool:
    db_url = get_database_url()
    if not db_url:
        return False
    try:
        with psycopg.connect(db_url, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
        return True
    except Exception:
        return False


def log_prediction(
    request_id: str,
    payload: dict,
    default_probability: float,
    risk_tier: str,
    decision: str,
    threshold_used: float,
    top_risk_drivers: list[dict],
    latency_ms: float,
) -> bool:
    db_url = get_database_url()
    if not db_url:
        return False
    sql = """
    INSERT INTO predictions_log (
        request_id, payload, default_probability, risk_tier,
        decision, threshold_used, top_risk_drivers, latency_ms
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
    """
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    request_id,
                    Jsonb(payload),
                    default_probability,
                    risk_tier,
                    decision,
                    threshold_used,
                    Jsonb(top_risk_drivers),
                    latency_ms,
                ),
            )
    return True


def save_feedback(
    request_id: str, actual_default: int, notes: Optional[str] = None
) -> bool:
    db_url = get_database_url()
    if not db_url:
        raise RuntimeError("DATABASE_URL is not configured")
    sql = """
    UPDATE predictions_log
    SET actual_default = %s,
        feedback_notes = %s,
        feedback_at = NOW()
    WHERE request_id = %s
    RETURNING request_id;
    """
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (actual_default, notes, request_id))
            return cur.fetchone() is not None