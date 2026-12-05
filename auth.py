"""
auth.py - Authentication, PBKDF2-HMAC-SHA256 Password Hashing & RBAC for DisputeX AI.

Provides local SQLite-backed user management for Indian merchant risk operations:
- Salted PBKDF2-HMAC-SHA256 password hashing with constant-time verification
- Role-Based Access Control (ADMIN vs RISK_ANALYST)
- Default demo accounts seeded safely for zero-friction evaluation & judge demos
"""

import hashlib
import hmac
import os
import re
from datetime import datetime
from typing import Any, Dict, Optional

from database import DEFAULT_DB_PATH, get_db_connection

PBKDF2_ITERATIONS = 200_000


def hash_password(password: str, salt: Optional[str] = None) -> str:
    """Hashes a plaintext password with a random 16-byte hex salt using PBKDF2-HMAC-SHA256."""
    if not salt:
        salt = os.urandom(16).hex()
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verifies a plaintext password against a stored 'salt$hex_digest' in constant time."""
    if not stored_hash or "$" not in stored_hash:
        return False
    salt, expected_hex = stored_hash.split("$", 1)
    candidate_hash = hash_password(password, salt=salt)
    return hmac.compare_digest(candidate_hash, stored_hash)


def ensure_users_table(db_path: str = DEFAULT_DB_PATH) -> None:
    """Creates the `users` table if needed and seeds default demo accounts idempotently."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            role TEXT NOT NULL,
            merchant_id TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            last_login TEXT
        );
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);")
    conn.commit()

    defaults = [
        (
            "USR_ADMIN_01",
            "admin",
            "Yadu Mahesh Yadav",
            "admin@bharatkart.in",
            "ADMIN",
            "MERCH_BHARAT_KART_01",
            "DisputeX@2026",
        ),
        (
            "USR_ANALYST_01",
            "analyst",
            "Priya Sharma",
            "analyst@bharatkart.in",
            "RISK_ANALYST",
            "MERCH_BHARAT_KART_01",
            "Analyst@2026",
        ),
    ]
    now_iso = datetime.now().isoformat()
    for uid, uname, fname, email, role, mid, raw_pw in defaults:
        exists = cur.execute(
            "SELECT 1 FROM users WHERE email = ? OR username = ?", (email, uname)
        ).fetchone()
        if not exists:
            cur.execute("""
                INSERT INTO users (
                    user_id, username, full_name, email, role,
                    merchant_id, password_hash, created_at, last_login
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
            """, (uid, uname, fname, email, role, mid, hash_password(raw_pw), now_iso))

    conn.commit()
    conn.close()


def authenticate_user(
    identifier: str,
    password: str,
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """
    Authenticates by email or username and updates `last_login`.
    Returns sanitized user dict (without password_hash) on success, else None.
    """
    ensure_users_table(db_path)
    ident = (identifier or "").strip().lower()
    if not ident or not password:
        return None

    conn = get_db_connection(db_path)
    cur = conn.cursor()
    row = cur.execute("""
        SELECT user_id, username, full_name, email, role, merchant_id, password_hash, created_at, last_login
        FROM users
        WHERE LOWER(email) = ? OR LOWER(username) = ?
        LIMIT 1
    """, (ident, ident)).fetchone()

    if not row or not verify_password(password, row["password_hash"]):
        conn.close()
        return None

    now_iso = datetime.now().isoformat()
    cur.execute("UPDATE users SET last_login = ? WHERE user_id = ?", (now_iso, row["user_id"]))
    conn.commit()
    conn.close()

    return {
        "user_id": row["user_id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "email": row["email"],
        "role": row["role"],
        "merchant_id": row["merchant_id"],
        "created_at": row["created_at"],
        "last_login": now_iso,
    }


def register_user(
    full_name: str,
    email: str,
    password: str,
    role: str = "RISK_ANALYST",
    db_path: str = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Registers a new merchant ops user with salted PBKDF2 hashing."""
    ensure_users_table(db_path)
    clean_name = (full_name or "").strip()
    clean_email = (email or "").strip().lower()
    clean_role = role if role in ("ADMIN", "RISK_ANALYST") else "RISK_ANALYST"

    if len(clean_name) < 2:
        return {"ok": False, "error": "Please enter your full name (at least 2 characters)."}
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", clean_email):
        return {"ok": False, "error": "Please enter a valid work email address."}
    if len(password or "") < 6:
        return {"ok": False, "error": "Password must be at least 6 characters long."}

    conn = get_db_connection(db_path)
    cur = conn.cursor()
    dup = cur.execute(
        "SELECT 1 FROM users WHERE LOWER(email) = ?", (clean_email,)
    ).fetchone()
    if dup:
        conn.close()
        return {"ok": False, "error": "An account with this email already exists."}

    cnt = cur.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    base_uname = re.sub(r"[^a-z0-9]", "", clean_email.split("@")[0]) or "operator"
    username = f"{base_uname}_{cnt + 1}"
    user_id = f"USR_{cnt + 1:04d}"
    now_iso = datetime.now().isoformat()

    cur.execute("""
        INSERT INTO users (
            user_id, username, full_name, email, role,
            merchant_id, password_hash, created_at, last_login
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        user_id,
        username,
        clean_name,
        clean_email,
        clean_role,
        "MERCH_BHARAT_KART_01",
        hash_password(password),
        now_iso,
        now_iso,
    ))
    conn.commit()
    conn.close()

    return {
        "ok": True,
        "user": {
            "user_id": user_id,
            "username": username,
            "full_name": clean_name,
            "email": clean_email,
            "role": clean_role,
            "merchant_id": "MERCH_BHARAT_KART_01",
            "created_at": now_iso,
            "last_login": now_iso,
        },
    }
