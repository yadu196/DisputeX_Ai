"""
api.py - Local Live FastAPI REST API & Payment Webhook Gateway for DisputeX AI.

Provides local REST endpoints (default http://127.0.0.1:8000, Swagger UI at /docs)
for real-time dashboard integration, automated CE 3.0 investigation, live AI complaint
triage, PDF dossier streaming, and payment webhook ingestion.
100% local execution — zero external APIs or cloud data transmission.
"""

import json
import os
import random
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ce3_engine import CE3Engine
from database import (
    DEFAULT_DB_PATH,
    create_complaint,
    ensure_complaints_tables,
    get_all_complaints,
    get_all_disputes,
    get_complaint_stats,
    get_db_connection,
    get_dispute_by_id,
    get_summary_stats,
    init_database,
    save_evidence_record,
    update_dispute_status,
)
from evidence_engine import EvidenceEngine
from generate_data import MERCHANT_ID, generate_synthetic_dataset
from ml_engine import DisputeAnomalyEngine
from privacy import (
    compute_evidence_hash,
    mask_card_number,
    pseudonymise_address,
    pseudonymise_email,
    pseudonymise_ip,
    pseudonymise_name,
)
from redressal_engine import LiveRedressalAI, compute_sla_status, seed_synthetic_complaints
from report_generator import generate_pdf_report

START_TIME = time.time()

app = FastAPI(
    title="DisputeX AI — Live Local REST & Webhook API",
    description=(
        "Autonomous E-Commerce Chargeback Investigation (Visa CE 3.0), "
        "Isolation Forest Anomaly Scoring, SHA-256 Custody Sealing, and Live AI Redressal API."
    ),
    version="1.0.0",
)

# Lazy singletons
_ml_engine: Optional[DisputeAnomalyEngine] = None
_redressal_ai: Optional[LiveRedressalAI] = None


def _ensure_ready() -> None:
    if not os.path.exists(DEFAULT_DB_PATH):
        generate_synthetic_dataset(DEFAULT_DB_PATH, verbose=False)
    else:
        ensure_complaints_tables(DEFAULT_DB_PATH)
        seed_synthetic_complaints(DEFAULT_DB_PATH, count=120, force=False)


def get_api_ml_engine() -> DisputeAnomalyEngine:
    global _ml_engine
    _ensure_ready()
    if _ml_engine is None:
        _ml_engine = DisputeAnomalyEngine(DEFAULT_DB_PATH)
        _ml_engine.train_and_evaluate()
    return _ml_engine


def get_api_redressal_ai() -> LiveRedressalAI:
    global _redressal_ai
    _ensure_ready()
    if _redressal_ai is None:
        _redressal_ai = LiveRedressalAI(DEFAULT_DB_PATH)
        _redressal_ai.train_and_evaluate()
    return _redressal_ai


class ComplaintTriageRequest(BaseModel):
    customer_id: str = Field(..., json_schema_extra={"example": "CUST_0001"})
    transaction_id: Optional[str] = Field(None, json_schema_extra={"example": "TXN_00001"})
    channel: str = Field("Live Chat", json_schema_extra={"example": "Live Chat"})
    subject: str = Field(..., min_length=3, json_schema_extra={"example": "Unauthorized RuPay transaction on card"})
    description: str = Field(..., min_length=5, json_schema_extra={"example": "I did not authorize this RuPay charge and will call my bank to file an NPCI dispute."})


class WebhookDisputeRequest(BaseModel):
    customer_id: Optional[str] = Field(None, description="Existing customer ID; auto-picks a customer with history if omitted.")
    amount: float = Field(4999.0, gt=0, le=500000)
    reason_code: str = Field("RUPAY-CNP", json_schema_extra={"example": "RUPAY-CNP"})
    item_category: str = Field("Electronics & Mobiles", json_schema_extra={"example": "Electronics & Mobiles"})
    simulate_ip_device_match: bool = Field(True, description="Whether incoming disputed tx matches customer historical IP/Device.")
    delivery_confirmed: bool = Field(True, description="Whether courier tracking & delivery are confirmed.")


@app.get("/api/v1/health")
def health_check() -> Dict[str, Any]:
    _ensure_ready()
    stats = get_summary_stats(DEFAULT_DB_PATH)
    cmp_stats = get_complaint_stats(DEFAULT_DB_PATH)
    return {
        "status": "online",
        "service": "DisputeX AI Local REST API",
        "uptime_seconds": round(time.time() - START_TIME, 2),
        "database_path": os.path.basename(DEFAULT_DB_PATH),
        "records": {
            "customers": stats["total_customers"],
            "transactions": stats["total_transactions"],
            "disputes": stats["total_disputes"],
            "complaints": cmp_stats["total_complaints"],
        },
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/v1/stats")
def get_live_stats() -> Dict[str, Any]:
    _ensure_ready()
    return {
        "disputes_summary": get_summary_stats(DEFAULT_DB_PATH),
        "complaints_summary": get_complaint_stats(DEFAULT_DB_PATH),
        "generated_at": datetime.now().isoformat(),
    }


@app.get("/api/v1/disputes")
def list_disputes(
    status: str = Query("ALL", description="ALL, OPEN, INVESTIGATED, WON, LOST"),
    ce3_status: str = Query("ALL", description="ALL, QUALIFIED, NOT_QUALIFIED, INCOMPLETE_EVIDENCE"),
    limit: int = Query(25, ge=1, le=200),
) -> Dict[str, Any]:
    _ensure_ready()
    df = get_all_disputes(DEFAULT_DB_PATH, filter_status=status, filter_ce3=ce3_status)
    records = []
    for _, row in df.head(limit).iterrows():
        records.append({
            "dispute_id": row["dispute_id"],
            "transaction_id": row["transaction_id"],
            "customer_name": pseudonymise_name(row["customer_name"]),
            "masked_card": mask_card_number(row["card_last4"], row["card_bin"]),
            "dispute_amount": float(row["dispute_amount"]),
            "reason_code": row["reason_code"],
            "dispute_date": row["dispute_date"],
            "status": row["status"],
            "ce3_eligibility_status": row["ce3_eligibility_status"],
            "ml_anomaly_score": row["ml_anomaly_score"],
        })
    return {"total_matching": len(df), "returned": len(records), "disputes": records}


@app.get("/api/v1/disputes/{dispute_id}")
def get_dispute_detail(dispute_id: str) -> Dict[str, Any]:
    _ensure_ready()
    row = get_dispute_by_id(dispute_id, DEFAULT_DB_PATH)
    if not row:
        raise HTTPException(status_code=404, detail=f"Dispute {dispute_id} not found")
    return {
        "dispute_id": row["dispute_id"],
        "transaction_id": row["transaction_id"],
        "reason_code": row["reason_code"],
        "reason_description": row["reason_description"],
        "dispute_amount": float(row["dispute_amount"]),
        "dispute_date": row["dispute_date"],
        "status": row["status"],
        "ce3_eligibility_status": row["ce3_eligibility_status"],
        "ml_anomaly_score": row["ml_anomaly_score"],
        "evidence_hash": row.get("evidence_hash"),
        "customer_masked": {
            "customer_id": row["customer_id"],
            "name": pseudonymise_name(row["customer_name"]),
            "email": pseudonymise_email(row["customer_email"]),
            "card": mask_card_number(row.get("card_last4") or "0000", row.get("card_bin") or "607094"),
            "ip_subnet": pseudonymise_ip(row.get("ip_address") or ""),
            "shipping_address": pseudonymise_address(row.get("shipping_address") or ""),
        },
        "fulfillment": {
            "carrier": row.get("carrier"),
            "tracking_number": row.get("tracking_number"),
            "delivery_status": row.get("delivery_status"),
        },
    }


@app.post("/api/v1/disputes/{dispute_id}/investigate")
def investigate_dispute(dispute_id: str) -> Dict[str, Any]:
    _ensure_ready()
    disp = get_dispute_by_id(dispute_id, DEFAULT_DB_PATH)
    if not disp:
        raise HTTPException(status_code=404, detail=f"Dispute {dispute_id} not found")

    ev_engine = EvidenceEngine(DEFAULT_DB_PATH)
    ce3_engine = CE3Engine()
    ml_engine = get_api_ml_engine()

    bundle = ev_engine.compile_evidence_bundle(dispute_id)
    ce3_res = ce3_engine.evaluate_bundle(bundle)
    ml_res = ml_engine.score_single_transaction(disp)

    ts = datetime.now().isoformat()
    hash_payload = {
        "dispute_id": dispute_id,
        "transaction_id": disp["transaction_id"],
        "ce3_status": ce3_res.overall_status,
        "qualifying_txs": ce3_res.qualifying_transaction_ids,
        "timestamp": ts,
    }
    ev_hash = compute_evidence_hash(hash_payload)

    save_evidence_record({
        "record_id": f"EV_{dispute_id}",
        "dispute_id": dispute_id,
        "compilation_timestamp": ts,
        "integrity_hash": ev_hash,
        "ce3_status": ce3_res.overall_status,
        "qualifying_tx_count": ce3_res.qualifying_transactions_found,
        "matched_elements": ", ".join(ce3_res.matched_core_elements),
        "rule_results_json": json.dumps([r.to_dict() for r in ce3_res.rule_checks]),
        "summary_json": json.dumps(ce3_res.to_dict()),
        "pdf_path": "",
    }, DEFAULT_DB_PATH)

    update_dispute_status(
        dispute_id=dispute_id,
        status="INVESTIGATED",
        ce3_status=ce3_res.overall_status,
        ml_score=ml_res["anomaly_score"],
        evidence_hash=ev_hash,
        compiled_at=ts,
        db_path=DEFAULT_DB_PATH,
    )

    return {
        "dispute_id": dispute_id,
        "verdict": ce3_res.overall_status,
        "is_eligible": ce3_res.is_eligible,
        "qualifying_transactions_found": ce3_res.qualifying_transactions_found,
        "qualifying_transaction_ids": ce3_res.qualifying_transaction_ids,
        "matched_core_elements": ce3_res.matched_core_elements,
        "rule_checks": [r.to_dict() for r in ce3_res.rule_checks],
        "ml_assessment": ml_res,
        "sha256_seal": ev_hash,
        "compiled_at": ts,
    }


@app.get("/api/v1/disputes/{dispute_id}/report")
def download_dispute_report(dispute_id: str):
    _ensure_ready()
    disp = get_dispute_by_id(dispute_id, DEFAULT_DB_PATH)
    if not disp:
        raise HTTPException(status_code=404, detail=f"Dispute {dispute_id} not found")

    ev_engine = EvidenceEngine(DEFAULT_DB_PATH)
    ce3_engine = CE3Engine()
    ml_engine = get_api_ml_engine()

    bundle = ev_engine.compile_evidence_bundle(dispute_id)
    ce3_res = ce3_engine.evaluate_bundle(bundle)
    ml_res = ml_engine.score_single_transaction(disp)
    pdf_path = generate_pdf_report(bundle, ce3_res.to_dict(), ml_res)

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=os.path.basename(pdf_path),
    )


@app.get("/api/v1/complaints")
def list_complaints(
    status: str = Query("ALL"),
    urgency: str = Query("ALL"),
    limit: int = Query(25, ge=1, le=200),
) -> Dict[str, Any]:
    _ensure_ready()
    df = get_all_complaints(DEFAULT_DB_PATH, filter_status=status, filter_urgency=urgency)
    items = []
    for _, row in df.head(limit).iterrows():
        sla = compute_sla_status(row.get("sla_deadline"), row.get("status"))
        items.append({
            "complaint_id": row["complaint_id"],
            "transaction_id": row.get("transaction_id"),
            "customer_name": pseudonymise_name(row["customer_name"]),
            "subject": row["subject"],
            "ai_category": row["ai_category"],
            "ai_urgency": row["ai_urgency"],
            "escalation_risk_score": float(row["escalation_risk_score"]),
            "status": row["status"],
            "sla_status": sla["label"],
        })
    return {"total_matching": len(df), "returned": len(items), "complaints": items}


@app.post("/api/v1/complaints/triage")
def live_triage_complaint(req: ComplaintTriageRequest) -> Dict[str, Any]:
    _ensure_ready()
    conn = get_db_connection(DEFAULT_DB_PATH)
    cust = conn.execute("SELECT * FROM customers WHERE customer_id = ?", (req.customer_id,)).fetchone()
    if not cust:
        conn.close()
        raise HTTPException(status_code=404, detail=f"Customer {req.customer_id} not found")

    tx_ctx: Dict[str, Any] = {}
    if req.transaction_id:
        tx_row = conn.execute("""
            SELECT t.*, del.carrier, del.tracking_number, del.delivery_status
            FROM transactions t
            LEFT JOIN deliveries del ON t.transaction_id = del.transaction_id
            WHERE t.transaction_id = ?
        """, (req.transaction_id,)).fetchone()
        if tx_row:
            tx_ctx = dict(tx_row)
    conn.close()

    ai = get_api_redressal_ai()
    triage = ai.analyze_complaint(
        subject=req.subject,
        description=req.description,
        tx_context=tx_ctx,
        customer_context=dict(cust),
    )

    cmp_id = create_complaint({
        "customer_id": req.customer_id,
        "transaction_id": req.transaction_id,
        "channel": req.channel,
        "subject": req.subject.strip(),
        "description": req.description.strip(),
        "ai_category": triage["ai_category"],
        "ai_confidence": triage["ai_confidence"],
        "ai_urgency": triage["ai_urgency"],
        "escalation_risk_score": triage["escalation_risk_score"],
        "sentiment_label": triage["sentiment_label"],
        "status": "ACTION_REQUIRED" if triage["ai_urgency"] in ("CRITICAL", "HIGH") else "OPEN",
        "sla_deadline": triage["sla_deadline"],
        "ai_recommended_action": triage["ai_recommended_action"],
        "ai_draft_reply": triage["ai_draft_reply"],
    }, timeline_note=f"Triaged via REST API ({triage['ai_category']}, Risk {triage['escalation_risk_score']}/100)", db_path=DEFAULT_DB_PATH)

    return {
        "complaint_id": cmp_id,
        "ai_category": triage["ai_category"],
        "ai_confidence": triage["ai_confidence"],
        "ai_urgency": triage["ai_urgency"],
        "escalation_risk_score": triage["escalation_risk_score"],
        "sentiment_label": triage["sentiment_label"],
        "sla_hours": triage["sla_hours"],
        "sla_deadline": triage["sla_deadline"],
        "detected_signals": triage["detected_signals"],
        "ai_recommended_action": triage["ai_recommended_action"],
    }


@app.post("/api/v1/webhooks/dispute")
def ingest_dispute_webhook(payload: WebhookDisputeRequest) -> Dict[str, Any]:
    """
    Live Webhook Ingestion Endpoint:
    Simulates an Indian payment gateway (e.g., Razorpay/PayU/NPCI RuPay) delivering a real-time chargeback event,
    writes transaction + delivery + dispute to SQLite, and executes immediate CE 3.0-inspired + ML triage.
    """
    _ensure_ready()
    conn = get_db_connection(DEFAULT_DB_PATH)

    now_dt = datetime.now()
    tx_time_dt = now_dt - timedelta(days=2)
    tx_time = tx_time_dt.replace(microsecond=0).isoformat()

    # Find customer + historical settled transaction inside 120-365d window relative to tx_time
    if payload.customer_id:
        hist = conn.execute("""
            SELECT t.*, c.name AS customer_name
            FROM transactions t
            JOIN customers c ON t.customer_id = c.customer_id
            WHERE t.customer_id = ?
            ORDER BY t.timestamp DESC LIMIT 1
        """, (payload.customer_id,)).fetchone()
    else:
        hist = conn.execute("""
            SELECT t.*, c.name AS customer_name
            FROM transactions t
            JOIN customers c ON t.customer_id = c.customer_id
            WHERE t.status = 'SETTLED'
              AND (julianday(?) - julianday(t.timestamp)) BETWEEN 125 AND 355
            GROUP BY t.customer_id
            HAVING COUNT(*) >= 2
            LIMIT 1
        """, (tx_time,)).fetchone()
        if not hist:
            hist = conn.execute("""
                SELECT t.*, c.name AS customer_name
                FROM transactions t
                JOIN customers c ON t.customer_id = c.customer_id
                WHERE t.status = 'SETTLED'
                ORDER BY t.timestamp DESC
                LIMIT 1
            """).fetchone()

    if not hist:
        conn.close()
        raise HTTPException(status_code=400, detail="No customer/transaction baseline found in database.")

    hist_dict = dict(hist)
    cust_id = hist_dict["customer_id"]

    tx_count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    del_count = conn.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0]
    disp_count = conn.execute("SELECT COUNT(*) FROM disputes").fetchone()[0]

    new_tx_id = f"TXN_{tx_count + 1:05d}"
    new_del_id = f"DEL_{del_count + 1:05d}"
    new_disp_id = f"DSP_{disp_count + 1:04d}"

    ip_val = hist_dict["ip_address"] if payload.simulate_ip_device_match else f"198.51.100.{random.randint(10, 240)}"
    dev_val = hist_dict["device_id"] if payload.simulate_ip_device_match else f"DEV_WEBHOOK_NEW_{random.randint(100, 999)}"
    ship_val = hist_dict["shipping_address"] if payload.simulate_ip_device_match else "Plot 42, Sector 18, Noida, UP 201301"
    conn.execute("""
        INSERT INTO transactions (
            transaction_id, customer_id, merchant_id, amount, currency, timestamp,
            payment_method, card_network, card_bin, card_last4,
            ip_address, device_id, device_type, shipping_address, billing_address,
            item_category, status, is_synthetic_anomaly, anomaly_label
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        new_tx_id, cust_id, MERCHANT_ID, payload.amount, "INR", tx_time,
        "RuPay Card", "RuPay", hist_dict.get("card_bin") or "607094", hist_dict.get("card_last4") or "1234",
        ip_val, dev_val, hist_dict.get("device_type") or "Android Chrome",
        ship_val, hist_dict.get("billing_address") or ship_val,
        payload.item_category, "DISPUTED", 0 if payload.simulate_ip_device_match else 1,
        "Live Webhook Event",
    ))

    trk = f"AWB{random.randint(10000000, 99999999)}" if payload.delivery_confirmed else ""
    conn.execute("""
        INSERT INTO deliveries (
            delivery_id, transaction_id, carrier, tracking_number,
            delivery_status, delivered_at, signature_present, proof_url
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        new_del_id, new_tx_id, "Blue Dart Express", trk,
        "DELIVERED" if payload.delivery_confirmed else "UNCONFIRMED",
        now_dt.replace(microsecond=0).isoformat() if payload.delivery_confirmed else None,
        1 if payload.delivery_confirmed else 0,
        f"https://proof.disputex.internal/pod/{trk}.png" if payload.delivery_confirmed else None,
    ))

    desc_map = {
        "RUPAY-CNP": "RuPay CNP - Unauthorized E-Commerce / Card-Not-Present Fraud",
        "RUPAY-NR": "RuPay NR - Goods / Merchandise Not Received",
        "RUPAY-ND": "RuPay ND - Defective or Not as Described Merchandise",
        "10.4": "RuPay CNP / 10.4-Equivalent Card-Not-Present Fraud",
    }
    now_clean_iso = now_dt.replace(microsecond=0).isoformat()
    conn.execute("""
        INSERT INTO disputes (
            dispute_id, transaction_id, reason_code, reason_description,
            dispute_amount, dispute_date, status, ce3_eligibility_status,
            ml_anomaly_score, evidence_compiled_at, evidence_hash, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        new_disp_id, new_tx_id, payload.reason_code,
        desc_map.get(payload.reason_code, f"RuPay {payload.reason_code} Dispute"),
        payload.amount, now_clean_iso, "OPEN", "PENDING_INVESTIGATION",
        None, None, None, now_clean_iso,
    ))
    conn.commit()
    conn.close()

    # Run immediate autonomous investigation on the newly ingested webhook dispute
    investigation_result = investigate_dispute(new_disp_id)
    return {
        "webhook_status": "INGESTED_AND_INVESTIGATED",
        "ingested_transaction_id": new_tx_id,
        "dispute_id": new_disp_id,
        "customer_masked": pseudonymise_name(hist_dict["customer_name"]),
        "investigation": investigation_result,
    }
