"""
Helper PostgreSQL untuk menyimpan riwayat prediksi cuaca/deteksi dan log chat.
"""
import json
import os
from contextlib import contextmanager

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except Exception:
    psycopg2 = None
    RealDictCursor = None


def _connect():
    if psycopg2 is None:
        raise RuntimeError("psycopg2 belum terpasang.")
    dsn = os.environ.get("DATABASE_URL", "").strip()
    if dsn:
        return psycopg2.connect(dsn, connect_timeout=3)
    return psycopg2.connect(
        host=os.environ.get("PGHOST", "127.0.0.1"),
        port=int(os.environ.get("PGPORT", "5432")),
        dbname=os.environ.get("PGDATABASE", "weather_app"),
        user=os.environ.get("PGUSER", "postgres"),
        password=os.environ.get("PGPASSWORD", "220707"),
        connect_timeout=3,
    )


@contextmanager
def get_conn():
    conn = _connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> tuple[bool, str | None]:
    """Buat tabel jika belum ada. Mengembalikan (ok, error_message)."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS predictions (
                        id SERIAL PRIMARY KEY,
                        filename TEXT NOT NULL,
                        weather_label TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        scores JSONB NOT NULL,
                        objects JSONB NOT NULL DEFAULT '[]'::jsonb,
                        face_count INTEGER NOT NULL DEFAULT 0,
                        faces JSONB NOT NULL DEFAULT '[]'::jsonb,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chat_logs (
                        id SERIAL PRIMARY KEY,
                        user_message TEXT NOT NULL,
                        assistant_reply TEXT NOT NULL,
                        model_name TEXT,
                        source TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
        return True, None
    except Exception as exc:
        return False, str(exc)


def check_db() -> tuple[bool, str | None]:
    """Cek koneksi PostgreSQL."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
        return True, None
    except Exception as exc:
        return False, str(exc)


def save_prediction(
    filename: str,
    weather_label: str,
    confidence: float,
    scores: list[dict],
    objects: list[dict],
    faces: list[dict],
) -> int | None:
    """Simpan hasil prediksi ke PostgreSQL. Mengembalikan ID baris atau None jika gagal."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO predictions
                        (filename, weather_label, confidence, scores, objects, face_count, faces)
                    VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s, %s::jsonb)
                    RETURNING id;
                    """,
                    (
                        filename,
                        weather_label,
                        float(confidence),
                        json.dumps(scores),
                        json.dumps(objects),
                        len(faces),
                        json.dumps(faces),
                    ),
                )
                row = cur.fetchone()
                return int(row[0]) if row else None
    except Exception:
        return None


def get_recent_predictions(limit: int = 10) -> tuple[list[dict], str | None]:
    """Ambil riwayat prediksi terbaru dari PostgreSQL."""
    try:
        with get_conn() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, filename, weather_label, confidence, scores, objects, face_count, created_at
                    FROM predictions
                    ORDER BY created_at DESC
                    LIMIT %s;
                    """,
                    (limit,),
                )
                rows = cur.fetchall()
                items = []
                for r in rows:
                    item = dict(r)
                    if item.get("created_at") is not None:
                        item["created_at"] = item["created_at"].isoformat()
                    items.append(item)
                return items, None
    except Exception as exc:
        return [], str(exc)


def save_chat_log(
    user_message: str,
    assistant_reply: str,
    model_name: str | None,
    source: str,
) -> int | None:
    """Simpan log percakapan ke PostgreSQL."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO chat_logs (user_message, assistant_reply, model_name, source)
                    VALUES (%s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (user_message, assistant_reply, model_name, source),
                )
                row = cur.fetchone()
                return int(row[0]) if row else None
    except Exception:
        return None
def get_recent_chat_logs(limit: int = 10) -> list[dict]:
    """Ambil riwayat percakapan terbaru dari PostgreSQL untuk memori AI."""
    try:
        with get_conn() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT user_message, assistant_reply
                    FROM chat_logs
                    ORDER BY id DESC
                    LIMIT %s;
                    """,
                    (limit,),
                )
                rows = cur.fetchall()
                rows.reverse()
                return [dict(r) for r in rows]
    except Exception:
        return []
