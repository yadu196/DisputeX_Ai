"""
database.py - SQLite Database Initialization, Schema & Relational Operations for DisputeX AI.
Provides persistent storage, indices for high-performance querying, and thread-safe connections.
"""

import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional
import pandas as pd

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disputex.db")


def get_db_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Creates a thread-safe connection to the SQLite database with row factory."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # Enable foreign keys and WAL mode for concurrent reads
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_database(db_path: str = DEFAULT_DB_PATH, drop_existing: bool = False) -> None:
    """Initializes tables and indexes for the DisputeX AI schema."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()

    if drop_existing:
        cur.executescript("""
            DROP TABLE IF EXISTS evidence_records;
            DROP TABLE IF EXISTS disputes;
            DROP TABLE IF EXISTS deliveries;
            DROP TABLE IF EXISTS transactions;
            DROP TABLE IF EXISTS customers;
        """)

    cur.executescript("""
        CREATE TABLE IF NOT EXISTS customers (
            customer_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            phone TEXT,
            account_created_at TEXT NOT NULL,
            risk_tier TEXT DEFAULT 'STANDARD'
        );

        CREATE TABLE IF NOT EXISTS transactions (
            transaction_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL REFERENCES customers(customer_id),
            merchant_id TEXT NOT NULL,
            amount REAL NOT NULL,
            currency TEXT DEFAULT 'USD',
            timestamp TEXT NOT NULL,
            payment_method TEXT,
            card_network TEXT,
            card_bin TEXT,
            card_last4 TEXT,
            ip_address TEXT,
            device_id TEXT,
            device_type TEXT,
            shipping_address TEXT,
            billing_address TEXT,
            item_category TEXT,
            status TEXT DEFAULT 'SETTLED',
            is_synthetic_anomaly INTEGER DEFAULT 0,
            anomaly_label TEXT
        );

        CREATE TABLE IF NOT EXISTS deliveries (
            delivery_id TEXT PRIMARY KEY,
            transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
            carrier TEXT,
            tracking_number TEXT,
            delivery_status TEXT,
            delivered_at TEXT,
            signature_present INTEGER DEFAULT 0,
            proof_url TEXT
        );

        CREATE TABLE IF NOT EXISTS disputes (
            dispute_id TEXT PRIMARY KEY,
            transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
            reason_code TEXT NOT NULL,
            reason_description TEXT,
            dispute_amount REAL NOT NULL,
            dispute_date TEXT NOT NULL,
            status TEXT DEFAULT 'OPEN',
            ce3_eligibility_status TEXT DEFAULT 'PENDING_INVESTIGATION',
            ml_anomaly_score REAL,
            evidence_compiled_at TEXT,
            evidence_hash TEXT,
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS evidence_records (
            record_id TEXT PRIMARY KEY,
            dispute_id TEXT NOT NULL REFERENCES disputes(dispute_id),
            compilation_timestamp TEXT NOT NULL,
            integrity_hash TEXT NOT NULL,
            ce3_status TEXT NOT NULL,
            qualifying_tx_count INTEGER DEFAULT 0,
            matched_elements TEXT,
            rule_results_json TEXT,
            summary_json TEXT,
            pdf_path TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_tx_customer ON transactions(customer_id);
        CREATE INDEX IF NOT EXISTS idx_tx_timestamp ON transactions(timestamp);
        CREATE INDEX IF NOT EXISTS idx_tx_merchant ON transactions(merchant_id);
        CREATE INDEX IF NOT EXISTS idx_disp_tx ON disputes(transaction_id);
        CREATE INDEX IF NOT EXISTS idx_disp_status ON disputes(status);
        CREATE INDEX IF NOT EXISTS idx_disp_ce3 ON disputes(ce3_eligibility_status);
        CREATE INDEX IF NOT EXISTS idx_deliv_tx ON deliveries(transaction_id);
    """)

    conn.commit()
    conn.close()


def get_all_disputes(
    db_path: str = DEFAULT_DB_PATH,
    filter_status: Optional[str] = None,
    filter_ce3: Optional[str] = None,
    search_query: Optional[str] = None,
) -> pd.DataFrame:
    """Retrieves all disputes joined with transaction and customer metadata."""
    query = """
        SELECT 
            d.dispute_id,
            d.transaction_id,
            d.reason_code,
            d.reason_description,
            d.dispute_amount,
            d.dispute_date,
            d.status,
            d.ce3_eligibility_status,
            d.ml_anomaly_score,
            d.evidence_compiled_at,
            d.evidence_hash,
            t.customer_id,
            t.merchant_id,
            t.timestamp AS tx_timestamp,
            t.card_network,
            t.card_bin,
            t.card_last4,
            t.item_category,
            t.is_synthetic_anomaly,
            c.name AS customer_name,
            c.email AS customer_email
        FROM disputes d
        JOIN transactions t ON d.transaction_id = t.transaction_id
        JOIN customers c ON t.customer_id = c.customer_id
        WHERE 1=1
    """
    params: List[Any] = []
    if filter_status and filter_status != "ALL":
        query += " AND d.status = ?"
        params.append(filter_status)
    if filter_ce3 and filter_ce3 != "ALL":
        query += " AND d.ce3_eligibility_status = ?"
        params.append(filter_ce3)
    if search_query:
        query += " AND (d.dispute_id LIKE ? OR d.transaction_id LIKE ? OR c.name LIKE ? OR c.email LIKE ?)"
        wildcard = f"%{search_query.strip()}%"
        params.extend([wildcard, wildcard, wildcard, wildcard])

    query += " ORDER BY d.dispute_date DESC"

    conn = get_db_connection(db_path)
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df


def get_dispute_by_id(dispute_id: str, db_path: str = DEFAULT_DB_PATH) -> Optional[Dict[str, Any]]:
    """Retrieves single dispute record with transaction, customer, and delivery details."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        SELECT 
            d.*,
            t.customer_id,
            t.merchant_id,
            t.amount AS original_amount,
            t.currency,
            t.timestamp AS tx_timestamp,
            t.payment_method,
            t.card_network,
            t.card_bin,
            t.card_last4,
            t.ip_address,
            t.device_id,
            t.device_type,
            t.shipping_address,
            t.billing_address,
            t.item_category,
            t.status AS tx_status,
            t.is_synthetic_anomaly,
            t.anomaly_label,
            c.name AS customer_name,
            c.email AS customer_email,
            c.phone AS customer_phone,
            c.account_created_at,
            c.risk_tier,
            del.delivery_id,
            del.carrier,
            del.tracking_number,
            del.delivery_status,
            del.delivered_at,
            del.signature_present,
            del.proof_url
        FROM disputes d
        JOIN transactions t ON d.transaction_id = t.transaction_id
        JOIN customers c ON t.customer_id = c.customer_id
        LEFT JOIN deliveries del ON t.transaction_id = del.transaction_id
        WHERE d.dispute_id = ?
    """, (dispute_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_customer_historical_transactions(
    customer_id: str,
    before_timestamp: str,
    db_path: str = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Retrieves all prior transactions and deliveries for the given customer before a cutoff date."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        SELECT 
            t.*,
            del.delivery_id,
            del.carrier,
            del.tracking_number,
            del.delivery_status,
            del.delivered_at,
            del.signature_present,
            (SELECT COUNT(*) FROM disputes d WHERE d.transaction_id = t.transaction_id) AS dispute_count
        FROM transactions t
        LEFT JOIN deliveries del ON t.transaction_id = del.transaction_id
        WHERE t.customer_id = ? AND t.timestamp < ?
        ORDER BY t.timestamp DESC
    """, (customer_id, before_timestamp))
    rows = cur.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def save_evidence_record(record_data: Dict[str, Any], db_path: str = DEFAULT_DB_PATH) -> None:
    """Inserts or updates an evidence record."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        INSERT OR REPLACE INTO evidence_records (
            record_id, dispute_id, compilation_timestamp, integrity_hash,
            ce3_status, qualifying_tx_count, matched_elements,
            rule_results_json, summary_json, pdf_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record_data["record_id"],
        record_data["dispute_id"],
        record_data["compilation_timestamp"],
        record_data["integrity_hash"],
        record_data["ce3_status"],
        record_data.get("qualifying_tx_count", 0),
        record_data.get("matched_elements", ""),
        record_data.get("rule_results_json", "{}"),
        record_data.get("summary_json", "{}"),
        record_data.get("pdf_path", "")
    ))
    conn.commit()
    conn.close()


def update_dispute_status(
    dispute_id: str,
    status: str,
    ce3_status: str,
    ml_score: Optional[float] = None,
    evidence_hash: Optional[str] = None,
    compiled_at: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Updates dispute state with investigation outcomes."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        UPDATE disputes
        SET status = ?,
            ce3_eligibility_status = ?,
            ml_anomaly_score = COALESCE(?, ml_anomaly_score),
            evidence_hash = COALESCE(?, evidence_hash),
            evidence_compiled_at = COALESCE(?, evidence_compiled_at)
        WHERE dispute_id = ?
    """, (status, ce3_status, ml_score, evidence_hash, compiled_at, dispute_id))
    conn.commit()
    conn.close()


def get_latest_evidence_record(dispute_id: str, db_path: str = DEFAULT_DB_PATH) -> Optional[Dict[str, Any]]:
    """Retrieves the most recent evidence record for a dispute."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        SELECT * FROM evidence_records 
        WHERE dispute_id = ? 
        ORDER BY compilation_timestamp DESC LIMIT 1
    """, (dispute_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_summary_stats(db_path: str = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Computes dynamic aggregate statistics from live database records."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*), COALESCE(SUM(dispute_amount), 0) FROM disputes")
    total_disputes, total_dispute_amount = cur.fetchone()

    cur.execute("""
        SELECT 
            ce3_eligibility_status, 
            COUNT(*), 
            COALESCE(SUM(dispute_amount), 0) 
        FROM disputes 
        GROUP BY ce3_eligibility_status
    """)
    eligibility_breakdown = {
        row[0]: {"count": row[1], "amount": row[2]} for row in cur.fetchall()
    }

    cur.execute("""
        SELECT 
            status, 
            COUNT(*), 
            COALESCE(SUM(dispute_amount), 0) 
        FROM disputes 
        GROUP BY status
    """)
    status_breakdown = {
        row[0]: {"count": row[1], "amount": row[2]} for row in cur.fetchall()
    }

    cur.execute("SELECT COUNT(*) FROM transactions")
    total_transactions = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM customers")
    total_customers = cur.fetchone()[0]

    conn.close()

    qualified_count = eligibility_breakdown.get("QUALIFIED", {}).get("count", 0)
    qualified_amount = eligibility_breakdown.get("QUALIFIED", {}).get("amount", 0.0)
    eligibility_rate = (qualified_count / total_disputes * 100) if total_disputes > 0 else 0.0

    return {
        "total_disputes": total_disputes,
        "total_dispute_amount": total_dispute_amount,
        "qualified_count": qualified_count,
        "qualified_amount": qualified_amount,
        "eligibility_rate": round(eligibility_rate, 1),
        "eligibility_breakdown": eligibility_breakdown,
        "status_breakdown": status_breakdown,
        "total_transactions": total_transactions,
        "total_customers": total_customers,
    }
