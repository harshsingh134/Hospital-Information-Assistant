"""SQLite database and structured data helpers for the Hospital Information Assistant."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def get_db_path() -> Path:
    """Resolve the SQLite database path relative to the project root."""
    configured = os.getenv("DATABASE_PATH", "").strip()
    if not configured:
        return PROJECT_ROOT / "hospital_assistant.db"
    path = Path(configured)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _get_connection() -> sqlite3.Connection:
    """Open a SQLite connection with dictionary-style row access."""
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the appointments and chat_history tables if they do not exist."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                booking_code TEXT UNIQUE NOT NULL,
                patient_name TEXT NOT NULL,
                patient_phone TEXT NOT NULL,
                department TEXT NOT NULL,
                doctor_name TEXT NOT NULL,
                preferred_date TEXT NOT NULL,
                preferred_time TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'Confirmed',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_history (session_id, id)"
        )
        conn.commit()


def load_departments() -> list[dict[str, Any]]:
    """Load department records from data/departments.json."""
    dept_path = DATA_DIR / "departments.json"
    if not dept_path.exists():
        return []
    with dept_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_doctors(department: str | None = None) -> list[dict[str, Any]]:
    """Load doctor records from data/doctors.json, optionally filtered by department."""
    doctors_path = DATA_DIR / "doctors.json"
    if not doctors_path.exists():
        return []
    with doctors_path.open("r", encoding="utf-8") as file:
        doctors: list[dict[str, Any]] = json.load(file)
    if department:
        target = department.strip().lower()
        return [d for d in doctors if d.get("department", "").strip().lower() == target]
    return doctors


def save_chat_message(session_id: str, role: str, message: str) -> None:
    """Persist a single chat turn for conversation continuity."""
    created_at = datetime.now(timezone.utc).isoformat()
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO chat_history (session_id, role, message, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, role, message, created_at),
        )
        conn.commit()


def get_chat_history(session_id: str, limit: int = 10) -> list[dict[str, str]]:
    """Fetch the most recent chat messages for a session in chronological order."""
    with _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT role, message, created_at
            FROM chat_history
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
    return [dict(row) for row in reversed(rows)]


def clear_chat_history(session_id: str) -> None:
    """Delete all stored chat history for a given session."""
    with _get_connection() as conn:
        conn.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
        conn.commit()


def create_appointment(
    patient_name: str,
    patient_phone: str,
    department: str,
    doctor_name: str,
    preferred_date: str,
    preferred_time: str,
    reason: str = "",
) -> dict[str, Any]:
    """Validate doctor/department against hospital records and store an appointment."""
    doctors = load_doctors()
    matched_doctor = next(
        (
            d
            for d in doctors
            if d.get("doctor_name", "").strip().lower() == doctor_name.strip().lower()
            and d.get("department", "").strip().lower() == department.strip().lower()
        ),
        None,
    )
    if not matched_doctor:
        raise ValueError(
            f"Doctor '{doctor_name}' in department '{department}' was not found in hospital records."
        )

    if matched_doctor.get("availability_status", "").strip().lower() == "on leave":
        raise ValueError(
            f"{matched_doctor['doctor_name']} is currently marked as 'On Leave' and unavailable for booking."
        )

    booking_code = f"APT-{uuid.uuid4().hex[:6].upper()}"
    created_at = datetime.now(timezone.utc).isoformat()

    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO appointments (
                booking_code, patient_name, patient_phone, department,
                doctor_name, preferred_date, preferred_time, reason, status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Confirmed', ?)
            """,
            (
                booking_code,
                patient_name.strip(),
                patient_phone.strip(),
                matched_doctor["department"],
                matched_doctor["doctor_name"],
                preferred_date.strip(),
                preferred_time.strip(),
                reason.strip(),
                created_at,
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM appointments WHERE booking_code = ?", (booking_code,)
        ).fetchone()

    return dict(row)


def list_appointments(limit: int = 50) -> list[dict[str, Any]]:
    """Return recent appointments ordered from newest to oldest."""
    with _get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM appointments ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]
