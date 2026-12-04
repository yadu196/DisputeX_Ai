# DisputeX AI — Autonomous E-Commerce Chargeback Dispute & Merchant Evidence Synthesis Engine

DisputeX AI is an end-to-end, locally running MVP designed to automate merchant chargeback dispute investigations under the **Visa Compelling Evidence 3.0 (CE 3.0)** framework. It features an automated evidence synthesis core, deterministic network rule verification, an unsupervised **Isolation Forest** machine learning anomaly detector, **PCI-DSS compliant pseudonymisation**, **SHA-256 cryptographic chain-of-custody sealing**, and publication-grade **PDF evidence dossier synthesis** using ReportLab.

---

## 🚀 Key Features

1. **Deterministic Visa CE 3.0 Engine:**
   - Evaluates Reason Code 10.4 (Card-Absent Fraud).
   - Validates the mandatory 120–365 calendar day qualifying historical transaction window.
   - Cross-references 2+ historical undisputed settled transactions with 0 prior fraud.
   - Verifies at least 2 matching core data elements (including mandatory IP Address or Device ID anchor).
   - Generates transparent, explainable rule-by-rule pass/fail verdicts with remediation advice.

2. **Unsupervised ML Anomaly Detection:**
   - Multi-tree Isolation Forest trained on 5,000 synthetic transactions.
   - Computes multivariate statistical anomaly scores and contributing risk factors.
   - Evaluated against labelled synthetic anomalies (Precision, Recall, F1, ROC-AUC).
   - Explicitly distinguishes statistical anomaly flags from legal/evidentiary proof of fraud.

3. **Privacy & Cryptographic Chain of Custody:**
   - PCI-DSS compliant: Never stores or processes CVV, PIN, or full PAN.
   - Cardholder numbers masked to `BIN + Last 4` (e.g. `4111 11** **** 1111`).
   - Customer personal data (names, emails, street addresses, IP subnets) pseudonymised.
   - Generates tamper-evident SHA-256 cryptographic hashes for evidence packets.

4. **Audit-Ready PDF Dossier Synthesis:**
   - Generates publication-grade PDF evidence packets using ReportLab.
   - Features case metadata, CE 3.0 compliance matrices, historical candidate tables, carrier tracking proofs, ML risk assessments, and SHA-256 cryptographic seals.

5. **Premium Fintech Dashboard:**
   - Modern dark-navy theme (`#0B132B`, `#0F172A`, `#1E293B`, `#0284C7`, `#10B981`).
   - Executive analytics with KPI cards and interactive Plotly visualizations.
   - Filterable dispute queue.
   - Interactive investigation workspace with 1-click autonomous triage and PDF downloads.
   - Model governance center and SQLite database inspector.

---

## 🛠️ Project Architecture

```
DisupteX_Ai/
├── .gitignore                   # Git exclusions for cache, local DB, and generated PDFs
├── app.py                       # Main Streamlit fintech dashboard & UI controller
├── ce3_engine.py                # Visa Compelling Evidence 3.0 deterministic rule evaluator
├── database.py                  # SQLite persistence layer, schema & relational CRUD operations
├── evidence_engine.py           # Evidence aggregation & historical element cross-matching
├── generate_data.py             # Reproducible synthetic dataset generator (Seed=42)
├── ml_engine.py                 # Isolation Forest anomaly detection, scoring & evaluation
├── privacy.py                   # Card masking, PII pseudonymisation & SHA-256 hashing
├── report_generator.py          # Publication-grade ReportLab PDF evidence generator
├── requirements.txt             # Project Python dependencies
├── run_sample_investigations.py # Batch runner for sample evidence dossiers across categories
├── test_disputex.py             # Automated unit and integration test suite
└── reports/                     # Output directory for generated PDF evidence dossiers
```

---

## 📦 Setup & Installation

### 1. Prerequisites
- Python 3.10+ (tested and compatible with Python 3.10, 3.11, 3.12, 3.13, 3.14)
- Pip package manager

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Initialize Synthetic Database (Optional)
The database auto-initializes on first launch, or you can regenerate it explicitly:
```bash
python3 generate_data.py
```

### 4. Run Automated Test Suite
```bash
python3 test_disputex.py
```

---

## 💻 Running the Application

Launch the Streamlit web dashboard locally:

```bash
python3 -m streamlit run app.py
```

Or run on a specific port in headless mode:
```bash
python3 -m streamlit run app.py --server.headless true --server.port 8501
```

Once started, open your web browser to:
**`http://localhost:8501`**

---

## 🧪 Test Results

The automated test suite (`test_disputex.py`) verifies all 6 core subsystems:

```
test_01_privacy_and_masking ... ok
test_02_database_queries ... ok
test_03_evidence_engine ... ok
test_04_ce3_deterministic_engine ... ok
test_05_ml_engine_anomaly_detection ... ok
test_06_reportlab_pdf_generation ... ok

----------------------------------------------------------------------
Ran 6 tests in 0.434s

OK (100% Passing)
```

---

## ⚠️ Known Limitations & Disclaimers

1. **Educational & Decision-Support Scope:**
   - DisputeX AI is an independent synthesis system modeled after Visa Compelling Evidence 3.0 specifications.
   - It is not officially certified by or affiliated with Visa Inc., Mastercard, or American Express.
   - Evidence packages assist merchant representment but do not guarantee reversal of chargeback liability by card issuers.

2. **Synthetic Data Boundaries:**
   - All customer names, card numbers, IP addresses, tracking numbers, and transaction logs are synthetically generated for demonstration. No real cardholder data is used.

3. **Machine Learning Distinction:**
   - The Isolation Forest algorithm measures mathematical multivariate outlier distance. High anomaly scores flag heightened risk for manual review; they do **not** constitute legal or contractual proof of fraud.
