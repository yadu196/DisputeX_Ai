"""
run_sample_investigations.py - Synthesizes and pre-generates investigation dossiers for sample cases across categories.
"""

import json
import os
from datetime import datetime
from ce3_engine import CE3Engine
from database import (
    DEFAULT_DB_PATH,
    get_all_disputes,
    get_dispute_by_id,
    save_evidence_record,
    update_dispute_status,
)
from evidence_engine import EvidenceEngine
from ml_engine import DisputeAnomalyEngine
from privacy import compute_evidence_hash
from report_generator import generate_pdf_report


def run_batch_investigations():
    ev_engine = EvidenceEngine(DEFAULT_DB_PATH)
    ce3_engine = CE3Engine()
    ml_engine = DisputeAnomalyEngine(DEFAULT_DB_PATH)
    ml_engine.train_and_evaluate()

    disputes_df = get_all_disputes(DEFAULT_DB_PATH)

    # Pick representative samples
    qualified_id = disputes_df[disputes_df["ce3_eligibility_status"] == "QUALIFIED"].iloc[0]["dispute_id"]
    not_qualified_id = disputes_df[disputes_df["ce3_eligibility_status"] == "NOT_QUALIFIED"].iloc[0]["dispute_id"]
    incomplete_id = disputes_df[disputes_df["ce3_eligibility_status"] == "INCOMPLETE_EVIDENCE"].iloc[0]["dispute_id"]

    sample_ids = [qualified_id, not_qualified_id, incomplete_id]
    print(f"[*] Processing sample cases: {sample_ids}")

    generated_reports = []

    for disp_id in sample_ids:
        disp_data = get_dispute_by_id(disp_id, DEFAULT_DB_PATH)
        bundle = ev_engine.compile_evidence_bundle(disp_id)
        ce3_res = ce3_engine.evaluate_bundle(bundle)
        ml_res = ml_engine.score_single_transaction(disp_data)

        ts = datetime.now().isoformat()
        hash_payload = {
            "dispute_id": disp_id,
            "transaction_id": disp_data["transaction_id"],
            "ce3_status": ce3_res.overall_status,
            "qualifying_txs": ce3_res.qualifying_transaction_ids,
            "timestamp": ts,
        }
        ev_hash = compute_evidence_hash(hash_payload)

        # Generate PDF report
        pdf_path = generate_pdf_report(
            evidence_bundle=bundle,
            ce3_summary=ce3_res.to_dict(),
            ml_assessment=ml_res,
        )

        # Save to DB
        save_evidence_record({
            "record_id": f"EV_{disp_id}",
            "dispute_id": disp_id,
            "compilation_timestamp": ts,
            "integrity_hash": ev_hash,
            "ce3_status": ce3_res.overall_status,
            "qualifying_tx_count": ce3_res.qualifying_transactions_found,
            "matched_elements": ", ".join(ce3_res.matched_core_elements),
            "rule_results_json": json.dumps([r.to_dict() for r in ce3_res.rule_checks]),
            "summary_json": json.dumps(ce3_res.to_dict()),
            "pdf_path": pdf_path,
        }, DEFAULT_DB_PATH)

        update_dispute_status(
            dispute_id=disp_id,
            status="INVESTIGATED",
            ce3_status=ce3_res.overall_status,
            ml_score=ml_res["anomaly_score"],
            evidence_hash=ev_hash,
            compiled_at=ts,
            db_path=DEFAULT_DB_PATH,
        )

        generated_reports.append({
            "dispute_id": disp_id,
            "verdict": ce3_res.overall_status,
            "pdf_path": pdf_path,
            "hash": ev_hash,
        })
        print(f"[✓] {disp_id} -> Verdict: {ce3_res.overall_status} | PDF: {os.path.basename(pdf_path)}")

    print(f"\n[✓] All {len(generated_reports)} sample dossiers successfully compiled into reports/ directory.")
    return generated_reports


if __name__ == "__main__":
    run_batch_investigations()
