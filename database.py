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
            DROP TABLE IF EXISTS complaint_timeline;
            DROP TABLE IF EXISTS complaints;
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
            currency TEXT DEFAULT 'INR',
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

        CREATE TABLE IF NOT EXISTS complaints (
            complaint_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL REFERENCES customers(customer_id),
            transaction_id TEXT REFERENCES transactions(transaction_id),
            linked_dispute_id TEXT REFERENCES disputes(dispute_id),
            channel TEXT DEFAULT 'In-App Support',
            subject TEXT NOT NULL,
            description TEXT NOT NULL,
            ai_category TEXT,
            ai_confidence REAL,
            ai_urgency TEXT DEFAULT 'MEDIUM',
            escalation_risk_score REAL DEFAULT 0.0,
            sentiment_label TEXT DEFAULT 'NEUTRAL',
            status TEXT DEFAULT 'OPEN',
            sla_deadline TEXT,
            ai_recommended_action TEXT,
            ai_draft_reply TEXT,
            resolution_notes TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            resolved_at TEXT
        );

        CREATE TABLE IF NOT EXISTS complaint_timeline (
            event_id TEXT PRIMARY KEY,
            complaint_id TEXT NOT NULL REFERENCES complaints(complaint_id),
            actor TEXT NOT NULL,
            event_type TEXT NOT NULL,
            notes TEXT,
            timestamp TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_tx_customer ON transactions(customer_id);
        CREATE INDEX IF NOT EXISTS idx_tx_timestamp ON transactions(timestamp);
        CREATE INDEX IF NOT EXISTS idx_tx_merchant ON transactions(merchant_id);
        CREATE INDEX IF NOT EXISTS idx_disp_tx ON disputes(transaction_id);
        CREATE INDEX IF NOT EXISTS idx_disp_status ON disputes(status);
        CREATE INDEX IF NOT EXISTS idx_disp_ce3 ON disputes(ce3_eligibility_status);
        CREATE INDEX IF NOT EXISTS idx_deliv_tx ON deliveries(transaction_id);
        CREATE INDEX IF NOT EXISTS idx_cmp_customer ON complaints(customer_id);
        CREATE INDEX IF NOT EXISTS idx_cmp_status ON complaints(status);
        CREATE INDEX IF NOT EXISTS idx_cmp_urgency ON complaints(ai_urgency);
        CREATE INDEX IF NOT EXISTS idx_cmp_timeline_cmp ON complaint_timeline(complaint_id);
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


def ensure_complaints_tables(db_path: str = DEFAULT_DB_PATH) -> None:
    """Idempotently creates complaints and complaint_timeline tables on existing DBs."""
    init_database(db_path, drop_existing=False)


def get_next_complaint_id(db_path: str = DEFAULT_DB_PATH) -> str:
    """Generates the next sequential complaint identifier (e.g. CMP_0121)."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM complaints")
    cnt = cur.fetchone()[0]
    conn.close()
    return f"CMP_{cnt + 1:04d}"


def create_complaint(
    complaint_data: Dict[str, Any],
    timeline_note: str = "Ticket logged and triaged by Live Redressal AI",
    actor: str = "LIVE_AI_TRIAGE",
    db_path: str = DEFAULT_DB_PATH,
) -> str:
    """Inserts a new complaint record and writes an initial timeline audit event."""
    ensure_complaints_tables(db_path)
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    now_iso = datetime.now().isoformat()
    cmp_id = complaint_data.get("complaint_id") or get_next_complaint_id(db_path)

    cur.execute("""
        INSERT INTO complaints (
            complaint_id, customer_id, transaction_id, linked_dispute_id,
            channel, subject, description, ai_category, ai_confidence,
            ai_urgency, escalation_risk_score, sentiment_label, status,
            sla_deadline, ai_recommended_action, ai_draft_reply,
            resolution_notes, created_at, updated_at, resolved_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        cmp_id,
        complaint_data["customer_id"],
        complaint_data.get("transaction_id"),
        complaint_data.get("linked_dispute_id"),
        complaint_data.get("channel", "In-App Support"),
        complaint_data["subject"],
        complaint_data["description"],
        complaint_data.get("ai_category"),
        complaint_data.get("ai_confidence"),
        complaint_data.get("ai_urgency", "MEDIUM"),
        complaint_data.get("escalation_risk_score", 0.0),
        complaint_data.get("sentiment_label", "NEUTRAL"),
        complaint_data.get("status", "OPEN"),
        complaint_data.get("sla_deadline"),
        complaint_data.get("ai_recommended_action"),
        complaint_data.get("ai_draft_reply"),
        complaint_data.get("resolution_notes", ""),
        complaint_data.get("created_at", now_iso),
        complaint_data.get("updated_at", now_iso),
        complaint_data.get("resolved_at"),
    ))

    event_id = f"EVT_{cmp_id}_001"
    cur.execute("""
        INSERT INTO complaint_timeline (event_id, complaint_id, actor, event_type, notes, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (event_id, cmp_id, actor, "CREATED_AND_TRIAGED", timeline_note, complaint_data.get("created_at", now_iso)))

    conn.commit()
    conn.close()
    return cmp_id


def update_complaint_redressal(
    complaint_id: str,
    status: str,
    resolution_notes: str = "",
    actor: str = "MERCHANT_OPS",
    event_type: str = "STATUS_UPDATED",
    ai_updates: Optional[Dict[str, Any]] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Updates complaint redressal status/AI analysis and appends an audit timeline entry."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    now_iso = datetime.now().isoformat()
    resolved_at = now_iso if status == "RESOLVED" else None

    if ai_updates:
        cur.execute("""
            UPDATE complaints
            SET status = ?,
                resolution_notes = CASE WHEN ? != '' THEN ? ELSE resolution_notes END,
                ai_category = COALESCE(?, ai_category),
                ai_confidence = COALESCE(?, ai_confidence),
                ai_urgency = COALESCE(?, ai_urgency),
                escalation_risk_score = COALESCE(?, escalation_risk_score),
                sentiment_label = COALESCE(?, sentiment_label),
                sla_deadline = COALESCE(?, sla_deadline),
                ai_recommended_action = COALESCE(?, ai_recommended_action),
                ai_draft_reply = COALESCE(?, ai_draft_reply),
                updated_at = ?,
                resolved_at = COALESCE(?, resolved_at)
            WHERE complaint_id = ?
        """, (
            status,
            resolution_notes, resolution_notes,
            ai_updates.get("ai_category"),
            ai_updates.get("ai_confidence"),
            ai_updates.get("ai_urgency"),
            ai_updates.get("escalation_risk_score"),
            ai_updates.get("sentiment_label"),
            ai_updates.get("sla_deadline"),
            ai_updates.get("ai_recommended_action"),
            ai_updates.get("ai_draft_reply"),
            now_iso,
            resolved_at,
            complaint_id,
        ))
    else:
        cur.execute("""
            UPDATE complaints
            SET status = ?,
                resolution_notes = CASE WHEN ? != '' THEN ? ELSE resolution_notes END,
                updated_at = ?,
                resolved_at = COALESCE(?, resolved_at)
            WHERE complaint_id = ?
        """, (status, resolution_notes, resolution_notes, now_iso, resolved_at, complaint_id))

    cur.execute("SELECT COUNT(*) FROM complaint_timeline WHERE complaint_id = ?", (complaint_id,))
    evt_count = cur.fetchone()[0]
    event_id = f"EVT_{complaint_id}_{evt_count + 1:03d}"
    note_text = resolution_notes.strip() or f"Status transitioned to {status}"
    cur.execute("""
        INSERT INTO complaint_timeline (event_id, complaint_id, actor, event_type, notes, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (event_id, complaint_id, actor, event_type, note_text, now_iso))

    conn.commit()
    conn.close()


def get_all_complaints(
    db_path: str = DEFAULT_DB_PATH,
    filter_status: Optional[str] = None,
    filter_urgency: Optional[str] = None,
    filter_category: Optional[str] = None,
    search_query: Optional[str] = None,
) -> pd.DataFrame:
    """Retrieves all customer complaints joined with customer and transaction context."""
    ensure_complaints_tables(db_path)
    query = """
        SELECT
            cmp.*,
            c.name AS customer_name,
            c.email AS customer_email,
            c.risk_tier AS customer_risk_tier,
            t.amount AS tx_amount,
            t.timestamp AS tx_timestamp,
            t.card_network,
            t.card_bin,
            t.card_last4,
            del.delivery_status,
            del.tracking_number
        FROM complaints cmp
        JOIN customers c ON cmp.customer_id = c.customer_id
        LEFT JOIN transactions t ON cmp.transaction_id = t.transaction_id
        LEFT JOIN deliveries del ON t.transaction_id = del.transaction_id
        WHERE 1=1
    """
    params: List[Any] = []
    if filter_status and filter_status != "ALL":
        query += " AND cmp.status = ?"
        params.append(filter_status)
    if filter_urgency and filter_urgency != "ALL":
        query += " AND cmp.ai_urgency = ?"
        params.append(filter_urgency)
    if filter_category and filter_category != "ALL":
        query += " AND cmp.ai_category = ?"
        params.append(filter_category)
    if search_query:
        query += " AND (cmp.complaint_id LIKE ? OR cmp.subject LIKE ? OR cmp.description LIKE ? OR c.name LIKE ? OR cmp.transaction_id LIKE ?)"
        wc = f"%{search_query.strip()}%"
        params.extend([wc, wc, wc, wc, wc])

    query += " ORDER BY cmp.created_at DESC"
    conn = get_db_connection(db_path)
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df


def get_complaint_by_id(complaint_id: str, db_path: str = DEFAULT_DB_PATH) -> Optional[Dict[str, Any]]:
    """Retrieves detailed single complaint with customer, transaction, delivery, and dispute context."""
    ensure_complaints_tables(db_path)
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        SELECT
            cmp.*,
            c.name AS customer_name,
            c.email AS customer_email,
            c.risk_tier AS customer_risk_tier,
            t.amount AS tx_amount,
            t.currency,
            t.timestamp AS tx_timestamp,
            t.card_network,
            t.card_bin,
            t.card_last4,
            t.ip_address,
            t.device_id,
            t.shipping_address,
            t.item_category,
            del.carrier,
            del.tracking_number,
            del.delivery_status,
            del.delivered_at,
            del.signature_present,
            (SELECT COUNT(*) FROM disputes d JOIN transactions tx ON d.transaction_id = tx.transaction_id WHERE tx.customer_id = cmp.customer_id) AS customer_dispute_count
        FROM complaints cmp
        JOIN customers c ON cmp.customer_id = c.customer_id
        LEFT JOIN transactions t ON cmp.transaction_id = t.transaction_id
        LEFT JOIN deliveries del ON t.transaction_id = del.transaction_id
        WHERE cmp.complaint_id = ?
    """, (complaint_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_complaint_timeline(complaint_id: str, db_path: str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Returns chronological audit events for a complaint."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        SELECT * FROM complaint_timeline
        WHERE complaint_id = ?
        ORDER BY timestamp ASC, event_id ASC
    """, (complaint_id,))
    rows = cur.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_complaint_stats(db_path: str = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Computes live SQLite aggregate metrics for the complaints redressal tracker."""
    ensure_complaints_tables(db_path)
    conn = get_db_connection(db_path)
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*), COALESCE(AVG(escalation_risk_score), 0.0) FROM complaints")
    total_complaints, avg_escalation = cur.fetchone()

    cur.execute("SELECT status, COUNT(*) FROM complaints GROUP BY status")
    status_counts = {row[0]: row[1] for row in cur.fetchall()}

    cur.execute("SELECT ai_urgency, COUNT(*) FROM complaints WHERE status NOT IN ('RESOLVED') GROUP BY ai_urgency")
    active_urgency_counts = {row[0]: row[1] for row in cur.fetchall()}

    now_iso = datetime.now().isoformat()
    cur.execute("""
        SELECT COUNT(*) FROM complaints
        WHERE status NOT IN ('RESOLVED', 'ESCALATED_TO_DISPUTE')
          AND sla_deadline IS NOT NULL AND sla_deadline < ?
    """, (now_iso,))
    sla_breached_count = cur.fetchone()[0]

    conn.close()

    resolved_count = status_counts.get("RESOLVED", 0)
    active_count = sum(v for k, v in status_counts.items() if k != "RESOLVED")
    critical_active = active_urgency_counts.get("CRITICAL", 0)
    resolution_rate = (resolved_count / total_complaints * 100.0) if total_complaints > 0 else 0.0

    return {
        "total_complaints": total_complaints,
        "active_count": active_count,
        "resolved_count": resolved_count,
        "resolution_rate": round(resolution_rate, 1),
        "critical_active": critical_active,
        "sla_breached_count": sla_breached_count,
        "avg_escalation_risk": round(float(avg_escalation), 1),
        "status_counts": status_counts,
        "active_urgency_counts": active_urgency_counts,
    }


def get_transaction_choices_for_complaints(limit: int = 150, db_path: str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Retrieves recent customer+transaction records for live complaint simulation."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        SELECT
            t.transaction_id,
            t.customer_id,
            t.amount,
            t.timestamp,
            t.item_category,
            t.device_id,
            c.name AS customer_name,
            c.email AS customer_email,
            c.risk_tier,
            del.carrier,
            del.tracking_number,
            del.delivery_status,
            (SELECT COUNT(*) FROM disputes d WHERE d.transaction_id = t.transaction_id) AS tx_has_dispute,
            (SELECT COUNT(*) FROM disputes d JOIN transactions tx ON d.transaction_id = tx.transaction_id WHERE tx.customer_id = t.customer_id) AS customer_dispute_count
        FROM transactions t
        JOIN customers c ON t.customer_id = c.customer_id
        LEFT JOIN deliveries del ON t.transaction_id = del.transaction_id
        ORDER BY t.timestamp DESC
        LIMIT ?
    """, (limit,))
    rows = cur.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def escalate_complaint_to_dispute(
    complaint_id: str,
    db_path: str = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Closed-loop escalation: converts an unresolved complaint into a formal RuPay dispute
    in `disputes`, links `linked_dispute_id` on `complaints`, updates status to
    `ESCALATED_TO_DISPUTE`, and logs an audit entry in `complaint_timeline`.
    """
    cmp_row = get_complaint_by_id(complaint_id, db_path)
    if not cmp_row:
        raise ValueError(f"Complaint {complaint_id} not found.")

    if cmp_row.get("linked_dispute_id"):
        return {
            "dispute_id": cmp_row["linked_dispute_id"],
            "already_linked": True,
            "transaction_id": cmp_row.get("transaction_id"),
        }

    conn = get_db_connection(db_path)
    cur = conn.cursor()

    tx_id = cmp_row.get("transaction_id")
    tx_amount = float(cmp_row.get("tx_amount") or 0.0)
    if not tx_id:
        tx_fallback = cur.execute(
            "SELECT transaction_id, amount FROM transactions WHERE customer_id = ? ORDER BY timestamp DESC LIMIT 1",
            (cmp_row["customer_id"],),
        ).fetchone()
        if not tx_fallback:
            conn.close()
            raise ValueError(f"No transaction available for customer {cmp_row['customer_id']} to escalate.")
        tx_id = tx_fallback["transaction_id"]
        tx_amount = float(tx_fallback["amount"])

    # If a dispute already exists for this transaction, link it cleanly
    existing_disp = cur.execute(
        "SELECT dispute_id FROM disputes WHERE transaction_id = ? LIMIT 1", (tx_id,)
    ).fetchone()

    now_iso = datetime.now().isoformat()
    cat_map = {
        "UNAUTHORIZED_TRANSACTION": ("RUPAY-CNP", "RuPay CNP - Unauthorized E-Commerce / Card-Not-Present Fraud"),
        "ITEM_NOT_RECEIVED": ("RUPAY-NR", "RuPay NR - Goods / Merchandise Not Received"),
        "DEFECTIVE_OR_NOT_AS_DESCRIBED": ("RUPAY-ND", "RuPay ND - Defective or Not as Described Merchandise"),
        "REFUND_NOT_PROCESSED": ("RUPAY-CNP", "RuPay Billing / Unprocessed Refund Escalation"),
        "DUPLICATE_CHARGE": ("RUPAY-CNP", "RuPay Duplicate Debit / Billing Escalation"),
    }
    rcode, rdesc = cat_map.get(
        str(cmp_row.get("ai_category") or ""),
        ("RUPAY-CNP", "RuPay CNP - Escalated Customer Redressal Dispute"),
    )

    if existing_disp:
        disp_id = existing_disp["dispute_id"]
    else:
        disp_cnt = cur.execute("SELECT COUNT(*) FROM disputes").fetchone()[0]
        disp_id = f"DSP_{disp_cnt + 1:04d}"
        cur.execute("""
            INSERT INTO disputes (
                dispute_id, transaction_id, reason_code, reason_description,
                dispute_amount, dispute_date, status, ce3_eligibility_status,
                ml_anomaly_score, evidence_compiled_at, evidence_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            disp_id, tx_id, rcode, rdesc, tx_amount, now_iso,
            "OPEN", "PENDING_INVESTIGATION", None, None, None, now_iso,
        ))

    cur.execute("""
        UPDATE complaints
        SET linked_dispute_id = ?,
            status = 'ESCALATED_TO_DISPUTE',
            resolution_notes = CASE
                WHEN resolution_notes IS NULL OR resolution_notes = ''
                THEN ?
                ELSE resolution_notes || ' | ' || ?
            END,
            updated_at = ?
        WHERE complaint_id = ?
    """, (
        disp_id,
        f"Escalated to formal RuPay dispute {disp_id} ({rcode})",
        f"Escalated to {disp_id}",
        now_iso,
        complaint_id,
    ))

    evt_cnt = cur.execute(
        "SELECT COUNT(*) FROM complaint_timeline WHERE complaint_id = ?", (complaint_id,)
    ).fetchone()[0]
    cur.execute("""
        INSERT INTO complaint_timeline (event_id, complaint_id, actor, event_type, notes, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        f"EVT_{complaint_id}_{evt_cnt + 1:03d}",
        complaint_id,
        "MERCHANT_OPS",
        "ESCALATED_TO_DISPUTE",
        f"Closed-loop escalation created/linked formal dispute {disp_id} ({rcode}) for CE 3.0 & ML investigation.",
        now_iso,
    ))

    conn.commit()
    conn.close()
    return {
        "dispute_id": disp_id,
        "already_linked": bool(existing_disp),
        "transaction_id": tx_id,
        "reason_code": rcode,
    }


def ensure_feedback_table(db_path: str = DEFAULT_DB_PATH) -> None:
    """Creates the user/judge feedback table if it does not exist."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            feedback_id TEXT PRIMARY KEY,
            user_name TEXT NOT NULL,
            user_role TEXT NOT NULL,
            rating INTEGER NOT NULL,
            ease_of_use INTEGER NOT NULL,
            favorite_module TEXT NOT NULL,
            would_recommend TEXT NOT NULL,
            comments TEXT,
            created_at TEXT NOT NULL
        );
    """)
    conn.commit()
    conn.close()


def submit_feedback(
    user_name: str,
    user_role: str,
    rating: int,
    ease_of_use: int,
    favorite_module: str,
    would_recommend: str,
    comments: str,
    db_path: str = DEFAULT_DB_PATH,
) -> str:
    """Persists a new feedback entry into SQLite and returns the generated feedback_id."""
    ensure_feedback_table(db_path)
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cnt = cur.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    fb_id = f"FB_{cnt + 1:04d}"
    now_iso = datetime.now().isoformat()
    cur.execute("""
        INSERT INTO feedback (
            feedback_id, user_name, user_role, rating, ease_of_use,
            favorite_module, would_recommend, comments, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        fb_id,
        (user_name or "Guest Evaluator").strip(),
        (user_role or "JUDGE").strip(),
        max(1, min(5, int(rating))),
        max(1, min(5, int(ease_of_use))),
        favorite_module,
        would_recommend,
        (comments or "").strip(),
        now_iso,
    ))
    conn.commit()
    conn.close()
    return fb_id


def get_feedback_summary(db_path: str = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Returns live feedback metrics and recent submissions from SQLite."""
    ensure_feedback_table(db_path)
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    row = cur.execute("""
        SELECT
            COUNT(*) AS total_count,
            COALESCE(AVG(rating), 0.0) AS avg_rating,
            COALESCE(AVG(ease_of_use), 0.0) AS avg_ease
        FROM feedback
    """).fetchone()
    rows = cur.execute("""
        SELECT * FROM feedback
        ORDER BY created_at DESC, feedback_id DESC
        LIMIT 25
    """).fetchall()
    conn.close()
    return {
        "total_count": int(row["total_count"]),
        "avg_rating": round(float(row["avg_rating"]), 2),
        "avg_ease": round(float(row["avg_ease"]), 2),
        "entries": [dict(r) for r in rows],
    }
