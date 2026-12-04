# DisputeX AI — Autonomous E-Commerce Chargeback Dispute & Merchant Evidence Synthesis Engine

DisputeX AI is an end-to-end, locally running MVP designed for **Indian e-commerce merchants** to automate **RuPay / NPCI Card-Not-Present (CNP)** chargeback investigations and customer complaints redressal using **CE 3.0-inspired deterministic rules**, an unsupervised **Isolation Forest** anomaly detector, a local **TF-IDF + Logistic Regression** complaint triage engine, **PCI-DSS / RBI compliant pseudonymisation**, **SHA-256 cryptographic chain-of-custody sealing**, a local **FastAPI REST/Webhook gateway**, and **ReportLab PDF evidence dossier synthesis**.

---

## 🚀 Key Features

1. **Deterministic RuPay Compelling Evidence Engine (CE 3.0-Inspired):**
   - Evaluates RuPay CNP Fraud (`RUPAY-CNP` - Unauthorized E-Commerce / Card-Not-Present Fraud).
   - Validates the mandatory 120–365 calendar day qualifying historical transaction window.
   - Cross-references 2+ historical undisputed settled transactions with 0 prior fraud.
   - Verifies at least 2 matching core data elements (including mandatory IP Address or Device ID anchor).
   - Generates transparent, explainable rule-by-rule pass/fail verdicts with remediation advice.

2. **Unsupervised ML Anomaly Detection:**
   - Multi-tree Isolation Forest trained on 5,000 synthetic Indian INR (`₹`) transactions.
   - Computes multivariate statistical anomaly scores and contributing risk factors.
   - Evaluated against labelled synthetic anomalies (Precision, Recall, F1, ROC-AUC).
   - Explicitly distinguishes statistical anomaly flags from legal/evidentiary proof of fraud.

3. **Live AI Complaints & Redressal Tracker:**
   - Local TF-IDF + Logistic Regression classifier triages customer complaints (`UNAUTHORIZED_TRANSACTION`, `ITEM_NOT_RECEIVED`, `DEFECTIVE_OR_NOT_AS_DESCRIBED`, `REFUND_NOT_PROCESSED`, `DUPLICATE_CHARGE`).
   - Scores chargeback escalation risk (`0–100`), assigns `4h–72h` SLAs, and drafts privacy-safe customer responses.

4. **Privacy & Cryptographic Chain of Custody:**
   - PCI-DSS / RBI compliant: Never stores or processes CVV, PIN, or full PAN.
   - Cardholder numbers masked to `BIN + Last 4` (e.g. `6070 94** **** 1111`).
   - Customer personal data (names, emails, street addresses, IP subnets) pseudonymised.
   - Generates tamper-evident SHA-256 cryptographic hashes for evidence packets.

5. **Local FastAPI REST & Webhook Gateway (`api.py`) + Institutional Fintech Dashboard (`app.py`):**
   - Obsidian Slate & Royal Cobalt dark theme (`.streamlit/config.toml` + `app.py`).
   - Live SQLite KPIs, Plotly charts, interactive investigation workspace, PDF downloads, and payment webhook simulation (`http://localhost:8000/docs`).

---

## 🛠️ Project Architecture

```
DisupteX_Ai/
├── .gitignore                   # Git exclusions for cache, local DB, and generated PDFs
├── .streamlit/config.toml       # Institutional dark fintech theme configuration
├── api.py                       # Local FastAPI REST API & payment webhook gateway
├── app.py                       # Main Streamlit fintech dashboard & UI controller
├── ce3_engine.py                # RuPay CE 3.0-inspired deterministic rule evaluator
├── database.py                  # SQLite persistence layer, schema & relational CRUD operations
├── evidence_engine.py           # Evidence aggregation & historical element cross-matching
├── generate_data.py             # Reproducible Indian RuPay synthetic dataset generator (Seed=42)
├── generate_project_report.py   # Technical architecture & workflow diagram PDF generator
├── ml_engine.py                 # Isolation Forest anomaly detection, scoring & evaluation
├── privacy.py                   # Card masking, PII pseudonymisation & SHA-256 hashing
├── redressal_engine.py          # Local TF-IDF + LogisticRegression complaints redressal AI
├── report_generator.py          # Publication-grade ReportLab PDF evidence generator
├── requirements.txt             # Project Python dependencies
├── run_sample_investigations.py # Batch runner for sample evidence dossiers across categories
├── test_disputex.py             # Automated unit and integration test suite (8/8 tests)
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
   - DisputeX AI is an independent synthesis system modeled after CE 3.0-style compelling evidence guidelines for Indian RuPay / NPCI Card-Not-Present disputes.
   - It is not officially certified by or affiliated with NPCI, RuPay, RBI, or any issuing bank.
   - Evidence packages assist merchant representment but do not guarantee reversal of chargeback liability by card issuers.

2. **Synthetic Data Boundaries:**
   - All customer names, card numbers, IP addresses, tracking numbers, and transaction logs are synthetically generated for demonstration. No real cardholder data is used.

3. **Machine Learning Distinction:**
   - The Isolation Forest algorithm measures mathematical multivariate outlier distance. High anomaly scores flag heightened risk for manual review; they do **not** constitute legal or contractual proof of fraud.
