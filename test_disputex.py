"""
test_disputex.py - Comprehensive Unit & Integration Test Suite for DisputeX AI.

Tests:
1. Privacy & Hashing (PCI-DSS masking, pseudonymisation, SHA-256 integrity)
2. Database Schema & Persistence
3. Data Generator Reproducibility & Record Integrity
4. Evidence Engine Aggregation & Core Element Matching
5. Visa CE 3.0 Deterministic Rule Engine
6. Isolation Forest Anomaly Detection & Model Evaluation
7. Publication-Grade PDF Evidence Dossier Generation
"""

import os
import sys
import unittest
from datetime import datetime

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database import (
    DEFAULT_DB_PATH,
    get_all_disputes,
    get_dispute_by_id,
    get_summary_stats,
    init_database,
)
from privacy import (
    compute_evidence_hash,
    mask_card_number,
    pseudonymise_address,
    pseudonymise_email,
    pseudonymise_ip,
    pseudonymise_name,
    verify_evidence_integrity,
)
from evidence_engine import EvidenceEngine
from ce3_engine import CE3Engine
from ml_engine import DisputeAnomalyEngine
from report_generator import generate_pdf_report


class TestDisputeXSuite(unittest.TestCase):

    def test_01_privacy_and_masking(self):
        """Validates PCI-DSS card masking and PII pseudonymisation."""
        # Card masking (RuPay BIN)
        masked = mask_card_number("1234", "607094")
        self.assertIn("6070", masked)
        self.assertIn("1234", masked)
        self.assertIn("**", masked)

        full_pan_masked = mask_card_number("6070942233445566")
        self.assertEqual(full_pan_masked, "6070 94** **** 5566")

        # Name pseudonymisation
        self.assertEqual(pseudonymise_name("Jane Doe"), "J*** D**")
        self.assertEqual(pseudonymise_name("Alice Smith"), "A**** S****")

        # Email pseudonymisation
        em = pseudonymise_email("customer.service@fintech.org")
        self.assertTrue(em.startswith("c***e@"))
        self.assertTrue(em.endswith(".org"))

        # IP pseudonymisation
        ip_masked = pseudonymise_ip("192.168.1.100")
        self.assertEqual(ip_masked, "192.168.1.xxx")

        # SHA-256 evidence hashing & tamper verification
        payload = {"dispute_id": "DSP_0001", "amount": 199.99, "status": "QUALIFIED"}
        h1 = compute_evidence_hash(payload)
        self.assertEqual(len(h1), 64)
        self.assertTrue(verify_evidence_integrity(payload, h1))

        # Tampered payload must fail
        tampered = {"dispute_id": "DSP_0001", "amount": 200.00, "status": "QUALIFIED"}
        self.assertFalse(verify_evidence_integrity(tampered, h1))

    def test_02_database_queries(self):
        """Validates persistent SQLite database and summary queries."""
        self.assertTrue(os.path.exists(DEFAULT_DB_PATH), "Database file must exist")
        stats = get_summary_stats(DEFAULT_DB_PATH)
        self.assertEqual(stats["total_customers"], 1000)
        self.assertEqual(stats["total_transactions"], 5000)
        self.assertEqual(stats["total_disputes"], 200)
        self.assertGreater(stats["total_dispute_amount"], 0)

        disputes_df = get_all_disputes(DEFAULT_DB_PATH)
        self.assertEqual(len(disputes_df), 200)
        self.assertIn("dispute_id", disputes_df.columns)
        self.assertIn("ce3_eligibility_status", disputes_df.columns)

    def test_03_evidence_engine(self):
        """Validates evidence retrieval and historical candidate matching."""
        engine = EvidenceEngine(DEFAULT_DB_PATH)
        bundle = engine.compile_evidence_bundle("DSP_0001")
        self.assertIsNotNone(bundle)
        self.assertEqual(bundle["dispute_id"], "DSP_0001")
        self.assertIn("historical_evaluations", bundle)
        self.assertGreater(len(bundle["historical_evaluations"]), 0)

        # Check fields in historical evaluations
        first_h = bundle["historical_evaluations"][0]
        self.assertIn("days_prior", first_h)
        self.assertIn("in_ce3_window", first_h)
        self.assertIn("matched_elements", first_h)
        self.assertIn("core_match_count", first_h)

    def test_04_ce3_deterministic_engine(self):
        """Validates CE 3.0 deterministic checks across different dispute types."""
        ev_engine = EvidenceEngine(DEFAULT_DB_PATH)
        ce3_engine = CE3Engine()

        # Find a known QUALIFIED dispute dynamically
        qual_df = get_all_disputes(DEFAULT_DB_PATH, filter_ce3="QUALIFIED")
        self.assertGreater(len(qual_df), 0)
        qual_id = qual_df.iloc[0]["dispute_id"]
        bundle_qual = ev_engine.compile_evidence_bundle(qual_id)
        res_qual = ce3_engine.evaluate_bundle(bundle_qual)
        self.assertEqual(res_qual.overall_status, "QUALIFIED")
        self.assertTrue(res_qual.is_eligible)
        self.assertGreaterEqual(res_qual.qualifying_transactions_found, 2)
        self.assertIn("DISCLAIMER", res_qual.disclaimer)
        self.assertIn("NPCI", res_qual.disclaimer)

        # Find a known NOT_QUALIFIED dispute
        disputes_df = get_all_disputes(DEFAULT_DB_PATH, filter_ce3="NOT_QUALIFIED")
        self.assertGreater(len(disputes_df), 0)
        not_qual_id = disputes_df.iloc[0]["dispute_id"]
        bundle_not_qual = ev_engine.compile_evidence_bundle(not_qual_id)
        res_not_qual = ce3_engine.evaluate_bundle(bundle_not_qual)
        self.assertEqual(res_not_qual.overall_status, "NOT_QUALIFIED")
        self.assertFalse(res_not_qual.is_eligible)

        # Find a known INCOMPLETE_EVIDENCE dispute
        disputes_df_inc = get_all_disputes(DEFAULT_DB_PATH, filter_ce3="INCOMPLETE_EVIDENCE")
        self.assertGreater(len(disputes_df_inc), 0)
        inc_id = disputes_df_inc.iloc[0]["dispute_id"]
        bundle_inc = ev_engine.compile_evidence_bundle(inc_id)
        res_inc = ce3_engine.evaluate_bundle(bundle_inc)
        self.assertEqual(res_inc.overall_status, "INCOMPLETE_EVIDENCE")
        self.assertFalse(res_inc.is_eligible)

    def test_05_ml_engine_anomaly_detection(self):
        """Validates Isolation Forest model training, metrics calculation, and inference."""
        ml = DisputeAnomalyEngine(DEFAULT_DB_PATH)
        eval_metrics = ml.train_and_evaluate()

        self.assertIn("precision", eval_metrics)
        self.assertIn("recall", eval_metrics)
        self.assertIn("f1_score", eval_metrics)
        self.assertIn("roc_auc", eval_metrics)
        self.assertIn("confusion_matrix", eval_metrics)
        self.assertGreater(eval_metrics["roc_auc"], 0.5)
        self.assertIn("feature_importance", eval_metrics)
        self.assertEqual(len(eval_metrics["feature_importance"]), 8)
        self.assertIn("importance_pct", eval_metrics["feature_importance"][0])

        # Inference on a single transaction
        test_tx = {
            "amount": 2850.00,
            "timestamp": "2026-11-20T03:15:00",
            "shipping_address": "123 Elm St, New York, NY",
            "billing_address": "999 Oak St, Los Angeles, CA",
            "device_id": None,
        }
        score_res = ml.score_single_transaction(test_tx)
        self.assertIn("anomaly_score", score_res)
        self.assertIn("risk_factors", score_res)
        self.assertGreater(len(score_res["risk_factors"]), 0)

    def test_06_reportlab_pdf_generation(self):
        """Validates publication-grade PDF evidence report generation."""
        ev_engine = EvidenceEngine(DEFAULT_DB_PATH)
        ce3_engine = CE3Engine()
        ml = DisputeAnomalyEngine(DEFAULT_DB_PATH)

        bundle = ev_engine.compile_evidence_bundle("DSP_0001")
        ce3_res = ce3_engine.evaluate_bundle(bundle)
        ml_res = ml.score_single_transaction(bundle["disputed_case"])

        pdf_path = generate_pdf_report(
            evidence_bundle=bundle,
            ce3_summary=ce3_res.to_dict(),
            ml_assessment=ml_res,
        )

        self.assertTrue(os.path.exists(pdf_path), "PDF file must exist on disk")
        file_size = os.path.getsize(pdf_path)
        self.assertGreater(file_size, 4000, "PDF file must be non-empty and well-formed")

        # Check PDF magic bytes '%PDF'
        with open(pdf_path, "rb") as f:
            header = f.read(4)
            self.assertEqual(header, b"%PDF", "File must have valid PDF header")

    def test_07_live_ai_complaints_redressal(self):
        """Validates Live AI complaints classification, risk scoring, privacy sanitization, and SLA tracking."""
        import shutil
        import tempfile
        from database import (
            create_complaint,
            escalate_complaint_to_dispute,
            get_all_complaints,
            get_complaint_by_id,
            get_complaint_stats,
            get_complaint_timeline,
            get_dispute_by_id,
            get_transaction_choices_for_complaints,
            update_complaint_redressal,
        )
        from redressal_engine import LiveRedressalAI, compute_sla_status, seed_synthetic_complaints

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "test_disputex.db")
            shutil.copy2(DEFAULT_DB_PATH, tmp_db)

            seeded = seed_synthetic_complaints(tmp_db, count=120, force=False)
            self.assertGreaterEqual(seeded, 120)

            ai = LiveRedressalAI(tmp_db)
            metrics = ai.train_and_evaluate()
            self.assertGreater(metrics["test_accuracy"], 0.85)
            self.assertGreater(metrics["macro_f1"], 0.85)

            tx_choices = get_transaction_choices_for_complaints(limit=5, db_path=tmp_db)
            self.assertGreater(len(tx_choices), 0)
            sample_tx = tx_choices[0]

            triage = ai.analyze_complaint(
                subject="Unauthorized RuPay transaction on my card",
                description="I never authorized this purchase and will call my bank to file an NPCI RuPay fraud dispute today!",
                tx_context=sample_tx,
                customer_context=sample_tx,
            )
            self.assertEqual(triage["ai_category"], "UNAUTHORIZED_TRANSACTION")
            self.assertIn(triage["ai_urgency"], ["CRITICAL", "HIGH"])
            self.assertGreaterEqual(triage["escalation_risk_score"], 55.0)
            self.assertNotIn("cvv", triage["ai_safe_context"])

            cmp_id = create_complaint({
                "customer_id": sample_tx["customer_id"],
                "transaction_id": sample_tx["transaction_id"],
                "subject": "Unauthorized RuPay transaction on my card",
                "description": "I never authorized this purchase and will call my bank to file an NPCI RuPay fraud dispute today!",
                "ai_category": triage["ai_category"],
                "ai_confidence": triage["ai_confidence"],
                "ai_urgency": triage["ai_urgency"],
                "escalation_risk_score": triage["escalation_risk_score"],
                "sentiment_label": triage["sentiment_label"],
                "status": "OPEN",
                "sla_deadline": triage["sla_deadline"],
                "ai_recommended_action": triage["ai_recommended_action"],
                "ai_draft_reply": triage["ai_draft_reply"],
            }, db_path=tmp_db)

            fetched = get_complaint_by_id(cmp_id, tmp_db)
            self.assertIsNotNone(fetched)
            self.assertEqual(fetched["status"], "OPEN")

            update_complaint_redressal(
                complaint_id=cmp_id,
                status="RESOLVED",
                resolution_notes="Verified session & issued confirmation.",
                db_path=tmp_db,
            )
            updated = get_complaint_by_id(cmp_id, tmp_db)
            self.assertEqual(updated["status"], "RESOLVED")
            timeline = get_complaint_timeline(cmp_id, tmp_db)
            self.assertEqual(len(timeline), 2)

            sla_done = compute_sla_status(updated["sla_deadline"], updated["status"])
            self.assertEqual(sla_done["state"], "MET")
            self.assertGreater(get_complaint_stats(tmp_db)["total_complaints"], 120)
            self.assertGreater(len(get_all_complaints(tmp_db)), 120)

            # Closed-loop escalation on a fresh open complaint
            esc_cmp_id = create_complaint({
                "customer_id": sample_tx["customer_id"],
                "transaction_id": sample_tx["transaction_id"],
                "subject": "Escalate RuPay dispute",
                "description": "Unresolved billing complaint requiring formal RuPay dispute escalation.",
                "ai_category": triage["ai_category"],
                "ai_confidence": triage["ai_confidence"],
                "ai_urgency": "CRITICAL",
                "escalation_risk_score": 92.0,
                "sentiment_label": "HIGH_FRUSTRATION",
                "status": "ACTION_REQUIRED",
                "sla_deadline": triage["sla_deadline"],
                "ai_recommended_action": triage["ai_recommended_action"],
                "ai_draft_reply": triage["ai_draft_reply"],
            }, db_path=tmp_db)
            esc_res = escalate_complaint_to_dispute(esc_cmp_id, db_path=tmp_db)
            self.assertTrue(esc_res["dispute_id"].startswith("DSP_"))
            esc_cmp = get_complaint_by_id(esc_cmp_id, tmp_db)
            self.assertEqual(esc_cmp["status"], "ESCALATED_TO_DISPUTE")
            self.assertEqual(esc_cmp["linked_dispute_id"], esc_res["dispute_id"])
            self.assertIsNotNone(get_dispute_by_id(esc_res["dispute_id"], tmp_db))
            esc_timeline = get_complaint_timeline(esc_cmp_id, tmp_db)
            self.assertEqual(esc_timeline[-1]["event_type"], "ESCALATED_TO_DISPUTE")

    def test_08_live_fastapi_endpoints(self):
        """Validates FastAPI REST API health, stats, disputes, investigation, and webhook ingestion."""
        import shutil
        import tempfile
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        import api

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "api_test.db")
            shutil.copy2(DEFAULT_DB_PATH, tmp_db)

            with patch.object(api, "DEFAULT_DB_PATH", tmp_db):
                api._ml_engine = None
                api._redressal_ai = None
                client = TestClient(api.app)

                r_health = client.get("/api/v1/health")
                self.assertEqual(r_health.status_code, 200)
                self.assertEqual(r_health.json()["status"], "online")

                r_stats = client.get("/api/v1/stats")
                self.assertEqual(r_stats.status_code, 200)
                self.assertEqual(r_stats.json()["disputes_summary"]["total_disputes"], 200)

                qual_id = get_all_disputes(tmp_db, filter_ce3="QUALIFIED").iloc[0]["dispute_id"]
                r_inv = client.post(f"/api/v1/disputes/{qual_id}/investigate")
                self.assertEqual(r_inv.status_code, 200)
                self.assertEqual(r_inv.json()["verdict"], "QUALIFIED")
                self.assertEqual(len(r_inv.json()["sha256_seal"]), 64)

                r_wh = client.post("/api/v1/webhooks/dispute", json={
                    "amount": 4999.0,
                    "reason_code": "RUPAY-CNP",
                    "item_category": "Electronics & Mobiles",
                    "simulate_ip_device_match": True,
                    "delivery_confirmed": True,
                })
                self.assertEqual(r_wh.status_code, 200)
                self.assertEqual(r_wh.json()["webhook_status"], "INGESTED_AND_INVESTIGATED")
                self.assertEqual(r_wh.json()["dispute_id"], "DSP_0201")

    def test_09_authentication_and_rbac(self):
        """Validates PBKDF2 password hashing, seeded role login, and registration guards."""
        import shutil
        import tempfile
        from auth import authenticate_user, ensure_users_table, hash_password, register_user, verify_password

        h = hash_password("Secret@123")
        self.assertIn("$", h)
        self.assertNotIn("Secret@123", h)
        self.assertTrue(verify_password("Secret@123", h))
        self.assertFalse(verify_password("WrongPass", h))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "auth_test.db")
            shutil.copy2(DEFAULT_DB_PATH, tmp_db)
            ensure_users_table(tmp_db)

            admin = authenticate_user("admin@bharatkart.in", "DisputeX@2026", tmp_db)
            self.assertIsNotNone(admin)
            self.assertEqual(admin["role"], "ADMIN")

            analyst = authenticate_user("analyst", "Analyst@2026", tmp_db)
            self.assertIsNotNone(analyst)
            self.assertEqual(analyst["role"], "RISK_ANALYST")

            self.assertIsNone(authenticate_user("admin@bharatkart.in", "wrongpass", tmp_db))

            reg = register_user("Rohan Deshmukh", "rohan@bharatkart.in", "StrongPass1!", "RISK_ANALYST", tmp_db)
            self.assertTrue(reg["ok"])
            self.assertEqual(reg["user"]["role"], "RISK_ANALYST")
            self.assertIsNotNone(authenticate_user("rohan@bharatkart.in", "StrongPass1!", tmp_db))

            dup = register_user("Rohan Dup", "rohan@bharatkart.in", "StrongPass1!", "ADMIN", tmp_db)
            self.assertFalse(dup["ok"])

    def test_10_feedback_persistence(self):
        """Validates persistent SQLite judge/user feedback submission and summary aggregation."""
        import shutil
        import tempfile
        from database import get_feedback_summary, submit_feedback

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "fb_test.db")
            shutil.copy2(DEFAULT_DB_PATH, tmp_db)

            fb_id = submit_feedback(
                user_name="Dr. Mehta",
                user_role="Judge / Faculty Evaluator",
                rating=5,
                ease_of_use=5,
                favorite_module="Explainable AI (XAI) Permutation Feature Importance",
                would_recommend="Yes — Production-Ready Architecture",
                comments="Crisp Blue & White UX with solid RuPay CE 3.0 logic.",
                db_path=tmp_db,
            )
            self.assertEqual(fb_id, "FB_0001")
            summary = get_feedback_summary(tmp_db)
            self.assertGreaterEqual(summary["total_count"], 1)
            self.assertEqual(summary["avg_rating"], 5.0)
            self.assertEqual(summary["entries"][0]["user_name"], "Dr. Mehta")


if __name__ == "__main__":
    unittest.main(verbosity=2)
