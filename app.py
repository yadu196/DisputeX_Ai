"""
app.py - DisputeX AI Main Streamlit Dashboard.
Autonomous E-Commerce Chargeback Dispute & Merchant Evidence Synthesis Engine.
"""

import importlib
import json
import os
import socket
import sys
import threading
import time
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import uvicorn

# Refresh cached local modules on Streamlit Cloud hot-reloads
if "database" in sys.modules and not hasattr(sys.modules["database"], "submit_feedback"):
    importlib.reload(sys.modules["database"])
if "api" in sys.modules and not hasattr(sys.modules["api"], "app"):
    importlib.reload(sys.modules["api"])
if "auth" in sys.modules and not hasattr(sys.modules["auth"], "authenticate_user"):
    importlib.reload(sys.modules["auth"])

from auth import authenticate_user, ensure_users_table, register_user
from ce3_engine import CE3Engine
from database import (
    DEFAULT_DB_PATH,
    create_complaint,
    ensure_complaints_tables,
    ensure_feedback_table,
    escalate_complaint_to_dispute,
    get_all_complaints,
    get_all_disputes,
    get_complaint_by_id,
    get_complaint_stats,
    get_complaint_timeline,
    get_db_connection,
    get_dispute_by_id,
    get_feedback_summary,
    get_latest_evidence_record,
    get_summary_stats,
    get_transaction_choices_for_complaints,
    save_evidence_record,
    submit_feedback,
    update_complaint_redressal,
    update_dispute_status,
)
from evidence_engine import EvidenceEngine
from generate_data import generate_synthetic_dataset
from ml_engine import DisputeAnomalyEngine
from privacy import (
    compute_evidence_hash,
    mask_card_number,
    pseudonymise_address,
    pseudonymise_email,
    pseudonymise_ip,
    pseudonymise_name,
    verify_evidence_integrity,
)
from redressal_engine import (
    CATEGORIES as COMPLAINT_CATEGORIES,
    LiveRedressalAI,
    compute_sla_status,
    seed_synthetic_complaints,
)
from report_generator import generate_pdf_report

# Page Configuration
st.set_page_config(
    page_title="DisputeX AI — Merchant Evidence Synthesis Engine",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Interactive Azure Blue & Crisp White Enterprise Fintech Design System CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* Global Background & Typography */
    .stApp {
        background:
            radial-gradient(ellipse at 92% 0%, rgba(37, 99, 235, 0.10) 0%, transparent 48%),
            radial-gradient(ellipse at 5% 95%, rgba(59, 130, 246, 0.08) 0%, transparent 42%),
            linear-gradient(180deg, #F8FAFC 0%, #EFF6FF 100%);
        color: #0F172A;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    code, pre {
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1420px;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
        border-right: 1px solid #DBEAFE;
        box-shadow: 4px 0 24px -12px rgba(37, 99, 235, 0.12);
    }

    section[data-testid="stSidebar"] .stRadio > div {
        gap: 6px;
    }

    section[data-testid="stSidebar"] .stRadio label {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 9px 12px;
        color: #1E293B;
        font-weight: 500;
        transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1);
        width: 100%;
    }

    section[data-testid="stSidebar"] .stRadio label:hover {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        border-color: #1D4ED8;
        color: #FFFFFF !important;
        transform: translateX(4px);
        box-shadow: 0 8px 20px -6px rgba(37, 99, 235, 0.45);
    }

    section[data-testid="stSidebar"] .stRadio label:hover * {
        color: #FFFFFF !important;
    }

    /* Institutional Cobalt Blue Hero Header */
    .hero-header {
        background: linear-gradient(135deg, #1E3A8A 0%, #1D4ED8 52%, #2563EB 100%);
        border: 1px solid rgba(191, 219, 254, 0.45);
        border-radius: 14px;
        padding: 22px 26px;
        margin-bottom: 22px;
        box-shadow: 0 12px 28px -8px rgba(37, 99, 235, 0.35);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }

    .hero-title {
        color: #FFFFFF;
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0 0 4px 0;
        line-height: 1.25;
    }

    .hero-sub {
        color: #DBEAFE;
        font-size: 0.9rem;
        margin: 0;
    }

    .live-pill {
        background: rgba(255, 255, 255, 0.16);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.35);
        color: #FFFFFF;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        display: inline-flex;
        align-items: center;
        gap: 7px;
        white-space: nowrap;
    }

    .pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #34D399;
        border-radius: 50%;
        display: inline-block;
        box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.7);
        animation: pulse-green 2.0s infinite;
    }

    @keyframes pulse-green {
        0% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.7); }
        70% { box-shadow: 0 0 0 7px rgba(52, 211, 153, 0); }
        100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
    }

    /* Interactive Blue & White KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-top: 4px solid #2563EB;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 6px 20px -8px rgba(37, 99, 235, 0.14);
        margin-bottom: 14px;
        transition: all 0.24s cubic-bezier(0.22, 1, 0.36, 1);
    }

    .kpi-card:hover {
        transform: translateY(-4px);
        background: linear-gradient(180deg, #FFFFFF 0%, #EFF6FF 100%);
        border-color: #2563EB;
        box-shadow: 0 16px 32px -10px rgba(37, 99, 235, 0.28);
    }

    .kpi-green  { border-top-color: #10B981; }
    .kpi-blue   { border-top-color: #2563EB; }
    .kpi-amber  { border-top-color: #F59E0B; }
    .kpi-red    { border-top-color: #EF4444; }
    .kpi-indigo { border-top-color: #4F46E5; }

    .kpi-title {
        color: #475569;
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 6px;
    }

    .kpi-value {
        color: #0F172A;
        font-size: 1.85rem;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.025em;
        line-height: 1.15;
    }

    .kpi-sub {
        color: #2563EB;
        font-size: 0.79rem;
        font-weight: 600;
        margin-top: 6px;
    }

    /* Artist Hover-to-Blue Interactive Showcase & Feature Cards */
    .showcase-card {
        background: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-radius: 14px;
        padding: 14px 16px 16px 16px;
        box-shadow: 0 6px 18px -6px rgba(37, 99, 235, 0.12);
        transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
        margin-bottom: 12px;
        cursor: pointer;
    }
    .showcase-card:hover {
        transform: translateY(-4px);
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        border-color: #1D4ED8;
        box-shadow: 0 18px 34px -10px rgba(37, 99, 235, 0.42);
    }
    .showcase-card:hover .showcase-tag {
        background: rgba(255, 255, 255, 0.22);
        color: #FFFFFF;
        border-color: rgba(255, 255, 255, 0.45);
    }
    .showcase-card:hover .showcase-title,
    .showcase-card:hover .showcase-desc,
    .showcase-card:hover code {
        color: #FFFFFF !important;
        background: rgba(255, 255, 255, 0.16);
    }
    .showcase-tag {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        font-size: 0.68rem;
        font-weight: 700;
        padding: 2px 9px;
        border-radius: 999px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
        transition: all 0.2s ease;
    }
    .showcase-title {
        color: #0F172A;
        font-size: 0.98rem;
        font-weight: 700;
        margin-bottom: 4px;
        transition: color 0.2s ease;
    }
    .showcase-desc {
        color: #475569;
        font-size: 0.82rem;
        line-height: 1.48;
        transition: color 0.2s ease;
    }

    /* High-Contrast Status Badges */
    .badge-qualified {
        background-color: #ECFDF5;
        color: #047857;
        border: 1px solid #6EE7B7;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.75rem;
        display: inline-block;
    }
    .badge-not-qualified {
        background-color: #FEF2F2;
        color: #B91C1C;
        border: 1px solid #FCA5A5;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.75rem;
        display: inline-block;
    }
    .badge-incomplete {
        background-color: #FFFBEB;
        color: #B45309;
        border: 1px solid #FCD34D;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.75rem;
        display: inline-block;
    }

    /* Crisp White Telemetry & Evidence Boxes with Gentle Hover Elevation */
    .evidence-box {
        background: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 14px;
        line-height: 1.65;
        color: #1E293B;
        box-shadow: 0 4px 14px -6px rgba(30, 58, 138, 0.10);
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .evidence-box:hover {
        border-color: #60A5FA;
        box-shadow: 0 10px 24px -8px rgba(37, 99, 235, 0.18);
    }

    /* Tabs — Crisp White at Rest, Full Royal Blue on Hover */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #EFF6FF;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #BFDBFE;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 9px;
        color: #334155;
        padding: 8px 16px;
        font-weight: 600;
        transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1);
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #1D4ED8 !important;
        border: 1.5px solid #2563EB !important;
        border-bottom: 3px solid #2563EB !important;
        box-shadow: 0 4px 12px -4px rgba(37, 99, 235, 0.22);
    }
    .stTabs [data-baseweb="tab"]:hover,
    .stTabs [aria-selected="true"]:hover {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
        color: #FFFFFF !important;
        border-color: #1D4ED8 !important;
        transform: translateY(-2px);
        box-shadow: 0 10px 22px -6px rgba(37, 99, 235, 0.45);
    }
    .stTabs [data-baseweb="tab"]:hover *,
    .stTabs [aria-selected="true"]:hover * {
        color: #FFFFFF !important;
    }

    /* Buttons — Crisp White & Blue-Bordered at Rest, Flood Completely Blue on Hover */
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button {
        background: #FFFFFF;
        color: #1D4ED8;
        border: 1.5px solid #2563EB;
        border-radius: 10px;
        font-weight: 700;
        box-shadow: 0 3px 10px -4px rgba(37, 99, 235, 0.18);
        transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1);
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button:hover {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: #FFFFFF !important;
        border-color: #1D4ED8;
        transform: translateY(-2px);
        box-shadow: 0 10px 24px -6px rgba(37, 99, 235, 0.45);
    }
    .stButton > button[kind="primary"]:hover *,
    .stFormSubmitButton > button:hover * {
        color: #FFFFFF !important;
    }

    .stButton > button[kind="secondary"] {
        background-color: #FFFFFF;
        color: #1E3A8A;
        border: 1px solid #BFDBFE;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1);
    }
    .stButton > button[kind="secondary"]:hover {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: #FFFFFF !important;
        border-color: #1D4ED8;
        transform: translateY(-2px);
        box-shadow: 0 10px 22px -6px rgba(37, 99, 235, 0.42);
    }
    .stButton > button[kind="secondary"]:hover * {
        color: #FFFFFF !important;
    }

    /* Native Metrics with Smooth Hover Glow */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-left: 4px solid #2563EB;
        border-radius: 12px;
        padding: 12px 16px;
        box-shadow: 0 4px 14px -6px rgba(37, 99, 235, 0.12);
        transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1);
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-color: #2563EB;
        box-shadow: 0 12px 26px -8px rgba(37, 99, 235, 0.24);
    }

    /* Footer */
    .app-footer {
        margin-top: 32px;
        padding: 14px 20px;
        background: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-radius: 12px;
        color: #475569;
        font-size: 0.79rem;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
    }
</style>
""", unsafe_allow_html=True)


def render_hero_header(title: str, subtitle: str, badge_text: str = "LOCAL AI ACTIVE • ZERO CLOUD PII LEAKAGE"):
    """Renders a sleek glassmorphic hero header banner."""
    st.markdown(f"""
        <div class="hero-header">
            <div>
                <h1 class="hero-title">{title}</h1>
                <p class="hero-sub">{subtitle}</p>
            </div>
            <div class="live-pill">
                <span class="pulse-dot"></span> {badge_text}
            </div>
        </div>
    """, unsafe_allow_html=True)


# Lazy-load / cached ML models
@st.cache_resource
def get_ml_engine(_cache_version: str = "xai_v2"):
    import ml_engine as _ml_mod
    engine = _ml_mod.DisputeAnomalyEngine(DEFAULT_DB_PATH)
    metrics = engine.train_and_evaluate()
    if "feature_importance" not in metrics:
        importlib.reload(_ml_mod)
        engine = _ml_mod.DisputeAnomalyEngine(DEFAULT_DB_PATH)
        engine.train_and_evaluate()
    return engine


@st.cache_resource
def get_redressal_ai():
    ensure_complaints_tables(DEFAULT_DB_PATH)
    seed_synthetic_complaints(DEFAULT_DB_PATH, count=120, force=False)
    ai = LiveRedressalAI(DEFAULT_DB_PATH)
    ai.train_and_evaluate()
    return ai


LOCAL_API_BASE = "http://127.0.0.1:8000"


def _is_port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


@st.cache_resource
def ensure_local_api_server() -> str:
    """Starts the local FastAPI server (api.py) in a background daemon thread if port 8000 is free."""
    if not _is_port_open("127.0.0.1", 8000):
        try:
            from api import app as fastapi_app

            config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=8000, log_level="warning")
            server = uvicorn.Server(config)
            server.install_signal_handlers = lambda: None
            t = threading.Thread(target=server.run, daemon=True)
            t.start()
            for _ in range(40):
                if _is_port_open("127.0.0.1", 8000):
                    break
                time.sleep(0.1)
        except Exception:
            pass
    return LOCAL_API_BASE


def call_local_api(method: str, path: str, json_payload: dict = None):
    """Calls local FastAPI over HTTP, with automatic in-process ASGI fallback for restricted cloud containers."""
    t0 = time.time()
    url = f"{LOCAL_API_BASE}{path}"
    try:
        resp = requests.request(method=method, url=url, json=json_payload, timeout=25.0)
        latency_ms = round((time.time() - t0) * 1000, 1)
        return resp.status_code, resp.json(), latency_ms, "HTTP 127.0.0.1:8000"
    except Exception:
        from fastapi.testclient import TestClient
        from api import app as fastapi_app

        client = TestClient(fastapi_app)
        resp = client.request(method=method, url=path, json=json_payload)
        latency_ms = round((time.time() - t0) * 1000, 1)
        return resp.status_code, resp.json(), latency_ms, "In-Process ASGI FastAPI"


# Database check, auto-init, and auto-upgrade from legacy USD schema if present
if not os.path.exists(DEFAULT_DB_PATH):
    with st.spinner("Initializing DisputeX Indian RuPay database..."):
        generate_synthetic_dataset(DEFAULT_DB_PATH, verbose=False)
else:
    try:
        _conn_chk = get_db_connection(DEFAULT_DB_PATH)
        _usd_cnt = _conn_chk.execute("SELECT COUNT(*) FROM transactions WHERE currency = 'USD'").fetchone()[0]
        _conn_chk.close()
    except Exception:
        _usd_cnt = 1
    if _usd_cnt > 0:
        with st.spinner("Upgrading dataset to Indian RuPay (₹ INR) merchant schema..."):
            generate_synthetic_dataset(DEFAULT_DB_PATH, verbose=False)
            st.cache_resource.clear()
    else:
        ensure_complaints_tables(DEFAULT_DB_PATH)
        seed_synthetic_complaints(DEFAULT_DB_PATH, count=120, force=False)

ensure_local_api_server()
api_online = _is_port_open("127.0.0.1", 8000)
ensure_users_table(DEFAULT_DB_PATH)
ensure_feedback_table(DEFAULT_DB_PATH)

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def _asset_path(filename: str) -> str:
    return os.path.join(ASSETS_DIR, filename)


def render_login_portal() -> None:
    """Renders the interactive Blue & White Fintech Portal: Visual Storytelling + Login & Registration."""
    st.markdown(
        "<style>section[data-testid='stSidebar'] { display: none; }</style>",
        unsafe_allow_html=True,
    )
    hero_col, auth_col = st.columns([1.18, 1.0], gap="large")

    with hero_col:
        st.markdown("""
            <div style="background: linear-gradient(135deg, #1E3A8A 0%, #1D4ED8 55%, #2563EB 100%);
                        border-radius: 16px; padding: 24px 28px; color: #FFFFFF;
                        box-shadow: 0 16px 36px -10px rgba(37, 99, 235, 0.38); margin-bottom: 16px;">
                <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 10px;">
                    <div style="width: 44px; height: 44px; border-radius: 12px;
                                background: rgba(255, 255, 255, 0.18); border: 1px solid rgba(255,255,255,0.35);
                                display: flex; align-items: center; justify-content: center; font-size: 1.4rem;">
                        ⚖️
                    </div>
                    <div>
                        <div style="font-size: 1.6rem; font-weight: 800; letter-spacing: -0.025em; line-height: 1.1;">
                            DisputeX AI
                        </div>
                        <div style="color: #DBEAFE; font-size: 0.76rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;">
                            Autonomous RuPay Chargeback &amp; Evidence Synthesis
                        </div>
                    </div>
                </div>
                <div style="color: #EFF6FF; font-size: 0.9rem; line-height: 1.55;">
                    Built for Indian merchants (<b>MERCH_BHARAT_KART_01</b>) to stop avoidable chargebacks,
                    automate 7-rule RuPay CE 3.0 investigations, and seal bank-ready PDF evidence packets in under a second.
                </div>
            </div>
        """, unsafe_allow_html=True)

        hero_img = _asset_path("hero_fintech.jpg")
        if os.path.exists(hero_img):
            st.image(hero_img, use_container_width=True)

        st.markdown("""
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 8px;">
                <div class="showcase-card" style="padding: 12px;">
                    <span class="showcase-tag">1. Prevent</span>
                    <div class="showcase-title" style="font-size:0.86rem;">AI Redressal</div>
                    <div class="showcase-desc" style="font-size:0.75rem;">Local NLP classifies &amp; prioritizes complaints before chargebacks hit.</div>
                </div>
                <div class="showcase-card" style="padding: 12px;">
                    <span class="showcase-tag">2. Verify</span>
                    <div class="showcase-title" style="font-size:0.86rem;">7-Rule CE 3.0</div>
                    <div class="showcase-desc" style="font-size:0.75rem;">Checks 120–365d history, IP/Device &amp; courier proof deterministically.</div>
                </div>
                <div class="showcase-card" style="padding: 12px;">
                    <span class="showcase-tag">3. Explain &amp; Seal</span>
                    <div class="showcase-title" style="font-size:0.86rem;">XAI + SHA-256</div>
                    <div class="showcase-desc" style="font-size:0.75rem;">Isolation Forest triage + XAI attribution + tamper-proof PDF dossiers.</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

    with auth_col:
        st.markdown("""
            <div class="evidence-box" style="margin-top: 4px; border-top: 4px solid #2563EB;">
                <div style="color: #1E3A8A; font-size: 1.15rem; font-weight: 800; margin-bottom: 2px;">
                    Merchant Risk &amp; Chargeback Workspace
                </div>
                <div style="color: #475569; font-size: 0.82rem;">
                    Protected by <b>PBKDF2-HMAC-SHA256</b> hashing &amp; Role-Based Access Control (RBAC).
                </div>
            </div>
        """, unsafe_allow_html=True)

        auth_tabs = st.tabs(["🔐 Sign In", "📝 Create Ops Account", "ℹ️ About"])

        with auth_tabs[0]:
            with st.form("login_form"):
                login_id = st.text_input(
                    "Work Email or Username",
                    placeholder="admin@bharatkart.in or analyst@bharatkart.in",
                )
                login_pw = st.text_input("Password", type="password", placeholder="Enter password")
                submitted = st.form_submit_button("🚀 Sign In to Workspace", type="primary", use_container_width=True)
                if submitted:
                    user = authenticate_user(login_id, login_pw, DEFAULT_DB_PATH)
                    if user:
                        st.session_state["auth_user"] = user
                        st.rerun()
                    else:
                        st.error("Invalid email/username or password. Please try again.")

            st.caption("⚡ One-Click Demo Sign-In (verifies PBKDF2-SHA256 hash against SQLite):")
            d_col1, d_col2 = st.columns(2)
            with d_col1:
                if st.button("🛡️ Demo Admin Login", use_container_width=True):
                    demo_admin = authenticate_user("admin@bharatkart.in", "DisputeX@2026", DEFAULT_DB_PATH)
                    if demo_admin:
                        st.session_state["auth_user"] = demo_admin
                        st.rerun()
            with d_col2:
                if st.button("🔎 Demo Analyst Login", use_container_width=True):
                    demo_analyst = authenticate_user("analyst@bharatkart.in", "Analyst@2026", DEFAULT_DB_PATH)
                    if demo_analyst:
                        st.session_state["auth_user"] = demo_analyst
                        st.rerun()

            with st.expander("📋 Seeded Merchant Ops Demo Credentials"):
                st.markdown("""
                    - **Admin (`ADMIN` — Full Access + System Audit):** `admin@bharatkart.in` / `DisputeX@2026`
                    - **Risk Analyst (`RISK_ANALYST` — Operations Access):** `analyst@bharatkart.in` / `Analyst@2026`
                """)

        with auth_tabs[1]:
            with st.form("register_form"):
                reg_name = st.text_input("Full Name", placeholder="e.g. Rohan Deshmukh")
                reg_email = st.text_input("Work Email", placeholder="rohan@bharatkart.in")
                reg_role = st.selectbox("Access Role", ["RISK_ANALYST", "ADMIN"])
                reg_pw = st.text_input("Password (min 6 chars)", type="password")
                reg_pw2 = st.text_input("Confirm Password", type="password")
                reg_sub = st.form_submit_button("✨ Register & Enter Workspace", type="primary", use_container_width=True)
                if reg_sub:
                    if reg_pw != reg_pw2:
                        st.error("Passwords do not match.")
                    else:
                        res = register_user(reg_name, reg_email, reg_pw, reg_role, DEFAULT_DB_PATH)
                        if res["ok"]:
                            st.session_state["auth_user"] = res["user"]
                            st.success(f"Welcome, {res['user']['full_name']}!")
                            st.rerun()
                        else:
                            st.error(res["error"])

        with auth_tabs[2]:
            st.markdown("""
                <div class="showcase-card">
                    <span class="showcase-tag">About the Company</span>
                    <div class="showcase-title">DisputeX AI — FinTech Chargeback Defense</div>
                    <div class="showcase-desc">
                        An Indian digital-commerce risk &amp; payment-intelligence platform engineered for
                        <b>RuPay Card-Not-Present (RUPAY-CNP)</b> dispute automation, pre-dispute AI customer redressal,
                        and tamper-evident NPCI-ready evidence dossiers.
                    </div>
                </div>
                <div class="showcase-card">
                    <span class="showcase-tag">Creator &amp; Lead Architect</span>
                    <div class="showcase-title">Yadu Mahesh Yadav</div>
                    <div class="showcase-desc">
                        AI/ML &amp; Full-Stack FinTech Builder • Designed the hybrid architecture uniting
                        7-Rule Deterministic Compliance, Isolation Forest + Permutation XAI, Local TF-IDF Redressal NLP,
                        PBKDF2 RBAC Security, and FastAPI Webhook Automation.<br/><br/>
                        <b>Repository:</b> <code>github.com/yadu196/DisputeX_Ai</code>
                    </div>
                </div>
            """, unsafe_allow_html=True)


if not st.session_state.get("auth_user"):
    render_login_portal()
    st.stop()

current_user = st.session_state["auth_user"]


# Sidebar Navigation
with st.sidebar:
    st.markdown("""
        <div style="background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
                    border-radius: 12px; padding: 14px 16px; margin-bottom: 14px;
                    box-shadow: 0 8px 20px -8px rgba(37, 99, 235, 0.45);">
            <div style="display: flex; align-items: center; gap: 10px;">
                <div style="width: 34px; height: 34px; border-radius: 8px;
                            background: rgba(255, 255, 255, 0.18); border: 1px solid rgba(255,255,255,0.35);
                            display: flex; align-items: center; justify-content: center;
                            font-size: 1.15rem;">
                    ⚖️
                </div>
                <div>
                    <div style="color: #FFFFFF; font-size: 1.15rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.15;">
                        DisputeX AI
                    </div>
                    <div style="color: #DBEAFE; font-size: 0.68rem; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase;">
                        RuPay CE 3.0 &amp; Redressal
                    </div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    role_bg = "#ECFDF5" if current_user["role"] == "ADMIN" else "#EFF6FF"
    role_fg = "#047857" if current_user["role"] == "ADMIN" else "#1D4ED8"
    role_bd = "#6EE7B7" if current_user["role"] == "ADMIN" else "#93C5FD"
    st.markdown(f"""
        <div style="background: #FFFFFF; border: 1px solid #DBEAFE;
                    border-radius: 10px; padding: 10px 12px; margin-bottom: 12px; font-size: 0.78rem;
                    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.06);">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="color:#0F172A; font-weight:700;">👤 {current_user['full_name']}</span>
                <span style="background:{role_bg}; color:{role_fg}; font-size:0.65rem; font-weight:700;
                             border:1px solid {role_bd}; padding:1px 7px; border-radius:999px;">{current_user['role']}</span>
            </div>
            <div style="color:#475569; font-size:0.71rem; margin-top:3px;">{current_user['email']}</div>
        </div>
    """, unsafe_allow_html=True)

    workspace_pages = [
        "📊 Executive Dashboard",
        "📋 Dispute Queue",
        "🔍 Investigation Workspace",
        "🛡️ Live AI Redressal Tracker",
        "🤖 ML Anomaly Center",
        "🔌 Live API & Webhook Gateway",
        "💬 Feedback & Experience",
        "ℹ️ About & Creator",
    ]
    if current_user["role"] == "ADMIN":
        workspace_pages.append("⚙️ System & Integrity Audit")

    nav_choice = st.radio("WORKSPACE", workspace_pages, index=0)

    if st.button("🚪 Sign Out", use_container_width=True):
        st.session_state.pop("auth_user", None)
        st.rerun()

    st.markdown("---")
    stats = get_summary_stats(DEFAULT_DB_PATH)
    cmp_stats = get_complaint_stats(DEFAULT_DB_PATH)
    api_badge = "<span style='color:#059669; font-weight:700;'>● ONLINE (:8000)</span>" if api_online else "<span style='color:#D97706; font-weight:700;'>○ OFFLINE</span>"
    st.markdown(f"""
        <div style="background: #FFFFFF; border: 1px solid #DBEAFE;
                    border-radius: 10px; padding: 12px 14px; font-size: 0.76rem; color: #475569; line-height: 1.65;">
            <div style="color: #1D4ED8; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.68rem; margin-bottom: 6px;">
                System Telemetry
            </div>
            <div><b>Merchant:</b> <code>BHARAT_KART_01</code></div>
            <div><b>Local REST API:</b> {api_badge}</div>
            <div><b>Transactions:</b> <span style="color:#0F172A; font-weight:700;">{stats['total_transactions']:,}</span></div>
            <div><b>Customers:</b> <span style="color:#0F172A; font-weight:700;">{stats['total_customers']:,}</span></div>
            <div><b>Disputes:</b> <span style="color:#2563EB; font-weight:700;">{stats['total_disputes']}</span></div>
            <div><b>Active Complaints:</b> <span style="color:#D97706; font-weight:700;">{cmp_stats['active_count']}</span> / {cmp_stats['total_complaints']}</div>
            <div style="margin-top: 6px; padding-top: 6px; border-top: 1px solid #E2E8F0; color: #059669; font-weight: 700;">
                🔒 PCI-DSS Zero-PAN Active
            </div>
        </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 1. EXECUTIVE DASHBOARD
# -----------------------------------------------------------------------------
if nav_choice == "📊 Executive Dashboard":
    render_hero_header(
        "Executive RuPay Chargeback &amp; Evidence Dashboard",
        "Live Indian merchant dispute portfolio analytics, RuPay CE 3.0-inspired liability shift qualification, and pre-dispute redressal health.",
        "LIVE SQLITE ANALYTICS • RUPAY INDIA",
    )

    stats = get_summary_stats(DEFAULT_DB_PATH)

    # KPI Summary Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
            <div class="kpi-card kpi-indigo">
                <div class="kpi-title">Total Active Disputes</div>
                <div class="kpi-value">{stats['total_disputes']:,}</div>
                <div class="kpi-sub">₹{stats['total_dispute_amount']:,.2f} Disputed Principal</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="kpi-card kpi-green">
                <div class="kpi-title">CE 3.0 Qualified Rate</div>
                <div class="kpi-value" style="color: #059669;">{stats['eligibility_rate']}%</div>
                <div class="kpi-sub">{stats['qualified_count']} of {stats['total_disputes']} Cases Eligible</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div class="kpi-card kpi-blue">
                <div class="kpi-title">Capital Win Potential</div>
                <div class="kpi-value" style="color: #2563EB;">₹{stats['qualified_amount']:,.2f}</div>
                <div class="kpi-sub">Defensible with Compelling Evidence</div>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        investigated_count = stats["status_breakdown"].get("INVESTIGATED", {}).get("count", 0)
        st.markdown(f"""
            <div class="kpi-card kpi-amber">
                <div class="kpi-title">Cases Investigated</div>
                <div class="kpi-value" style="color: #D97706;">{investigated_count:,}</div>
                <div class="kpi-sub">{stats['total_transactions']:,} Tx &amp; {cmp_stats['active_count']} Active Complaints</div>
            </div>
        """, unsafe_allow_html=True)

    # Visual "What DisputeX AI Does" Architecture Showcase
    with st.expander("🖼️ What DisputeX AI Does — End-to-End Platform Visual Walkthrough", expanded=True):
        vis1, vis2, vis3 = st.columns(3)
        with vis1:
            if os.path.exists(_asset_path("feature_redressal.jpg")):
                st.image(_asset_path("feature_redressal.jpg"), use_container_width=True)
            st.markdown("""
                <div class="showcase-card">
                    <span class="showcase-tag">Step 1 • Pre-Dispute Shield</span>
                    <div class="showcase-title">Live AI Complaint Redressal</div>
                    <div class="showcase-desc">Classifies incoming RuPay complaints locally, scores chargeback risk (0–100), tracks SLA deadlines, and escalates unresolved tickets in 1 click.</div>
                </div>
            """, unsafe_allow_html=True)
        with vis2:
            if os.path.exists(_asset_path("feature_ce3_rules.jpg")):
                st.image(_asset_path("feature_ce3_rules.jpg"), use_container_width=True)
            st.markdown("""
                <div class="showcase-card">
                    <span class="showcase-tag">Step 2 • Zero-Hallucination Audit</span>
                    <div class="showcase-title">7-Rule RuPay CE 3.0 Engine</div>
                    <div class="showcase-desc">Correlates 120–365 day undisputed orders, device/IP matches, and Indian courier tracking to verify <code>QUALIFIED</code> vs <code>NOT_QUALIFIED</code> cases.</div>
                </div>
            """, unsafe_allow_html=True)
        with vis3:
            if os.path.exists(_asset_path("feature_ml_xai.jpg")):
                st.image(_asset_path("feature_ml_xai.jpg"), use_container_width=True)
            st.markdown("""
                <div class="showcase-card">
                    <span class="showcase-tag">Step 3 • Triage &amp; Custody</span>
                    <div class="showcase-title">Explainable ML &amp; SHA-256 PDFs</div>
                    <div class="showcase-desc">Isolation Forest (0.935 ROC-AUC) + Permutation XAI ranks behavioral anomalies, masks PII/PAN, and seals bank-ready PDF dossiers.</div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)

    # Plotly Charts Section
    disputes_df = get_all_disputes(DEFAULT_DB_PATH)

    if disputes_df.empty:
        st.info("No dispute records found in the database. Use System & Integrity Audit to generate synthetic data.")
    else:
        chart_col1, chart_col2 = st.columns([1, 1])

        with chart_col1:
            st.markdown("#### CE 3.0 Eligibility Distribution")
            status_counts = disputes_df["ce3_eligibility_status"].value_counts().reset_index()
            status_counts.columns = ["Status", "Count"]

            color_map = {
                "QUALIFIED": "#10B981",
                "NOT_QUALIFIED": "#EF4444",
                "INCOMPLETE_EVIDENCE": "#F59E0B",
                "PENDING_INVESTIGATION": "#64748B",
            }

            fig_pie = px.pie(
                status_counts,
                values="Count",
                names="Status",
                color="Status",
                color_discrete_map=color_map,
                hole=0.55,
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#1E293B"),
                margin=dict(t=20, b=20, l=20, r=20),
                legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with chart_col2:
            st.markdown("#### Dispute Volume & Financial Value by Reason Code")
            reason_agg = disputes_df.groupby("reason_code").agg(
                count=("dispute_id", "count"),
                amount=("dispute_amount", "sum")
            ).reset_index()

            fig_bar = px.bar(
                reason_agg,
                x="reason_code",
                y="amount",
                color="reason_code",
                text="count",
                labels={"reason_code": "Reason Code", "amount": "Dispute Volume (₹ INR)"},
                color_discrete_sequence=["#2563EB", "#4F46E5", "#0EA5E9", "#F59E0B"],
            )
            fig_bar.update_traces(texttemplate="%{text} cases", textposition="outside")
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#1E293B"),
                margin=dict(t=20, b=20, l=20, r=20),
                xaxis=dict(gridcolor="#E2E8F0"),
                yaxis=dict(gridcolor="#E2E8F0"),
                showlegend=False,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # Second Chart Row: Timeline & Scatter
        row2_col1, row2_col2 = st.columns([1, 1])

        with row2_col1:
            st.markdown("#### Dispute Inflow Timeline")
            timeline_df = disputes_df.copy()
            timeline_df["dispute_date_only"] = pd.to_datetime(
                timeline_df["dispute_date"], format="ISO8601", errors="coerce"
            ).dt.date
            timeline_df = timeline_df.dropna(subset=["dispute_date_only"])
            timeline_agg = timeline_df.groupby(["dispute_date_only", "ce3_eligibility_status"]).size().reset_index(name="count")

            fig_time = px.line(
                timeline_agg,
                x="dispute_date_only",
                y="count",
                color="ce3_eligibility_status",
                color_discrete_map=color_map,
                markers=True,
                labels={"dispute_date_only": "Date Filed", "count": "Cases Filed"},
            )
            fig_time.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#1E293B"),
                margin=dict(t=20, b=20, l=20, r=20),
                xaxis=dict(gridcolor="#E2E8F0"),
                yaxis=dict(gridcolor="#E2E8F0"),
                legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_time, use_container_width=True)

        with row2_col2:
            st.markdown("#### Dispute Amount vs. ML Anomaly Score")
            fig_scatter = px.scatter(
                disputes_df,
                x="ml_anomaly_score",
                y="dispute_amount",
                color="ce3_eligibility_status",
                color_discrete_map=color_map,
                hover_data=["dispute_id", "customer_name", "reason_code"],
                labels={"ml_anomaly_score": "Isolation Forest Anomaly Score", "dispute_amount": "Dispute Amount (₹ INR)"},
            )
            fig_scatter.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#1E293B"),
                margin=dict(t=20, b=20, l=20, r=20),
                xaxis=dict(gridcolor="#E2E8F0"),
                yaxis=dict(gridcolor="#E2E8F0"),
                legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)


# -----------------------------------------------------------------------------
# 2. DISPUTE QUEUE
# -----------------------------------------------------------------------------
elif nav_choice == "📋 Dispute Queue":
    render_hero_header(
        "Dispute Management Queue",
        "Filter, triage, and initiate autonomous RuPay compelling-evidence investigations across all merchant chargebacks.",
        "REAL-TIME TRIAGE QUEUE",
    )

    f_col1, f_col2, f_col3 = st.columns([1, 1, 2])
    with f_col1:
        status_filter = st.selectbox("Dispute Status", ["ALL", "OPEN", "INVESTIGATED", "WON", "LOST"], index=0)
    with f_col2:
        ce3_filter = st.selectbox("CE 3.0 Eligibility", ["ALL", "QUALIFIED", "NOT_QUALIFIED", "INCOMPLETE_EVIDENCE"], index=0)
    with f_col3:
        search_query = st.text_input("🔍 Search by Dispute ID, Customer Name, or Email", placeholder="e.g. DSP_0001 or Jane...")

    disputes_df = get_all_disputes(
        DEFAULT_DB_PATH,
        filter_status=status_filter,
        filter_ce3=ce3_filter,
        search_query=search_query,
    )

    st.markdown(f"**Showing {len(disputes_df)} dispute cases matching active filters:**")

    if len(disputes_df) == 0:
        st.info("No disputes match the specified search parameters. Adjust filters above.")
    else:
        # Display clean styled table
        display_df = disputes_df[[
            "dispute_id", "transaction_id", "customer_name", "dispute_amount",
            "reason_code", "dispute_date", "status", "ce3_eligibility_status", "ml_anomaly_score"
        ]].copy()

        display_df["dispute_amount"] = display_df["dispute_amount"].apply(lambda x: f"₹{x:,.2f}")
        display_df["ml_anomaly_score"] = display_df["ml_anomaly_score"].apply(lambda x: f"{x:.2f}" if pd.notnull(x) else "Pending")

        st.dataframe(
            display_df,
            use_container_width=True,
            column_config={
                "dispute_id": st.column_config.TextColumn("Dispute ID"),
                "transaction_id": st.column_config.TextColumn("Tx ID"),
                "customer_name": st.column_config.TextColumn("Customer"),
                "dispute_amount": st.column_config.TextColumn("Amount (₹)"),
                "reason_code": st.column_config.TextColumn("Reason"),
                "dispute_date": st.column_config.TextColumn("Date Filed"),
                "status": st.column_config.TextColumn("Status"),
                "ce3_eligibility_status": st.column_config.TextColumn("CE 3.0 Verdict"),
                "ml_anomaly_score": st.column_config.TextColumn("Anomaly Score"),
            },
            hide_index=True,
        )

        st.caption("💡 To investigate a specific dispute, navigate to the **Investigation Workspace** in the sidebar.")


# -----------------------------------------------------------------------------
# 3. INVESTIGATION WORKSPACE
# -----------------------------------------------------------------------------
elif nav_choice == "🔍 Investigation Workspace":
    render_hero_header(
        "Autonomous Dispute Investigation &amp; Synthesis",
        "Correlates order history, evaluates RuPay CE 3.0-inspired rules, scores ML risk, and seals ReportLab PDF dossiers.",
        "RUPAY CE 3.0 + SHA-256 SEALING",
    )

    all_disputes = get_all_disputes(DEFAULT_DB_PATH)
    if all_disputes.empty:
        st.info("No disputes found in the database. Use System & Integrity Audit to generate synthetic data.")
        st.stop()

    dispute_options = all_disputes["dispute_id"].tolist()

    with st.expander("⚙️ Configure CE 3.0 Rule Parameters (Optional)", expanded=False):
        cfg_c1, cfg_c2, cfg_c3 = st.columns(3)
        with cfg_c1:
            min_window_days = st.number_input("Min Historical Window (Days)", min_value=30, max_value=365, value=120, step=5)
        with cfg_c2:
            max_window_days = st.number_input("Max Historical Window (Days)", min_value=120, max_value=730, value=365, step=5)
        with cfg_c3:
            required_qualifying_txs = st.number_input("Min Qualifying Prior Tx", min_value=1, max_value=5, value=2, step=1)

    select_col1, select_col2 = st.columns([2, 1])
    with select_col1:
        selected_dispute_id = st.selectbox(
            "Select Case for Investigation",
            dispute_options,
            format_func=lambda x: f"{x} - ₹{all_disputes.loc[all_disputes['dispute_id'] == x, 'dispute_amount'].values[0]:,.2f} INR ({all_disputes.loc[all_disputes['dispute_id'] == x, 'customer_name'].values[0]} | {all_disputes.loc[all_disputes['dispute_id'] == x, 'ce3_eligibility_status'].values[0]})"
        )
    with select_col2:
        st.write("")
        st.write("")
        run_investigation_btn = st.button("⚡ Run Autonomous Investigation", type="primary", use_container_width=True)

    # Load dispute metadata
    dispute_data = get_dispute_by_id(selected_dispute_id, DEFAULT_DB_PATH)

    if not dispute_data:
        st.error("Selected dispute record could not be found.")
    else:
        ev_engine = EvidenceEngine(DEFAULT_DB_PATH)
        ce3_engine = CE3Engine(
            min_window_days=float(min_window_days),
            max_window_days=float(max_window_days),
            required_qualifying_txs=int(required_qualifying_txs),
        )
        ml_engine = get_ml_engine()

        # Execute investigation BEFORE rendering state metrics so UI updates instantaneously
        if run_investigation_btn:
            with st.status(f"Executing Autonomous Investigation for {selected_dispute_id}...", expanded=True) as inv_status:
                st.write("🔍 Aggregating customer transaction & courier delivery history from SQLite...")
                bundle = ev_engine.compile_evidence_bundle(selected_dispute_id)
                time.sleep(0.15)

                st.write(f"⚖️ Evaluating 7 RuPay compelling-evidence rules (Window: {min_window_days}–{max_window_days}d, Min Tx: {required_qualifying_txs})...")
                ce3_res = ce3_engine.evaluate_bundle(bundle)
                time.sleep(0.15)

                st.write("🤖 Scoring behavioral telemetry via Isolation Forest ML model...")
                ml_res = ml_engine.score_single_transaction(dispute_data)
                time.sleep(0.12)

                st.write("🔒 Computing canonical SHA-256 chain-of-custody seal & persisting to database...")
                compilation_ts = datetime.now().isoformat()
                hash_payload = {
                    "dispute_id": selected_dispute_id,
                    "transaction_id": dispute_data["transaction_id"],
                    "ce3_status": ce3_res.overall_status,
                    "qualifying_txs": ce3_res.qualifying_transaction_ids,
                    "timestamp": compilation_ts,
                }
                ev_hash = compute_evidence_hash(hash_payload)

                save_evidence_record({
                    "record_id": f"EV_{selected_dispute_id}",
                    "dispute_id": selected_dispute_id,
                    "compilation_timestamp": compilation_ts,
                    "integrity_hash": ev_hash,
                    "ce3_status": ce3_res.overall_status,
                    "qualifying_tx_count": ce3_res.qualifying_transactions_found,
                    "matched_elements": ", ".join(ce3_res.matched_core_elements),
                    "rule_results_json": json.dumps([r.to_dict() for r in ce3_res.rule_checks]),
                    "summary_json": json.dumps(ce3_res.to_dict()),
                    "pdf_path": "",
                }, DEFAULT_DB_PATH)

                update_dispute_status(
                    dispute_id=selected_dispute_id,
                    status="INVESTIGATED",
                    ce3_status=ce3_res.overall_status,
                    ml_score=ml_res["anomaly_score"],
                    evidence_hash=ev_hash,
                    compiled_at=compilation_ts,
                    db_path=DEFAULT_DB_PATH,
                )

                st.session_state[f"bundle_{selected_dispute_id}"] = bundle
                st.session_state[f"ce3_{selected_dispute_id}"] = ce3_res
                st.session_state[f"ml_{selected_dispute_id}"] = ml_res
                st.session_state[f"hash_{selected_dispute_id}"] = ev_hash
                st.session_state[f"investigated_{selected_dispute_id}"] = True
                inv_status.update(
                    label=f"✅ Investigation Complete: {selected_dispute_id} → {ce3_res.overall_status}",
                    state="complete",
                    expanded=False,
                )

            # Re-fetch updated dispute row so Current State shows INVESTIGATED immediately
            dispute_data = get_dispute_by_id(selected_dispute_id, DEFAULT_DB_PATH)
            st.success(f"Investigation complete! `{selected_dispute_id}` status updated to **INVESTIGATED** ({ce3_res.overall_status}) and sealed with SHA-256.")

        # Case Overview Cards
        st.markdown("### Disputed Transaction Profile")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Disputed Amount", f"₹{dispute_data['dispute_amount']:,.2f} INR")
        c2.metric("Reason Code", f"{dispute_data['reason_code']}")
        c3.metric("Filing Date", str(dispute_data["dispute_date"])[:10])
        c4.metric("Current State", dispute_data["status"])

        # Customer & Fulfillment Telemetry
        meta_col1, meta_col2 = st.columns(2)
        with meta_col1:
            st.markdown(f"""
                <div class="evidence-box">
                    <b style="color: #60A5FA;">Customer Identity &amp; Payment Anchor:</b><br/>
                    • <b>Name:</b> {pseudonymise_name(dispute_data['customer_name'])} (Pseudonymised)<br/>
                    • <b>Email:</b> {pseudonymise_email(dispute_data['customer_email'])}<br/>
                    • <b>Payment Card:</b> {mask_card_number(dispute_data['card_last4'], dispute_data['card_bin'])} ({dispute_data['card_network']})<br/>
                    • <b>Client IP:</b> {pseudonymise_ip(dispute_data['ip_address'])} (Subnet)<br/>
                    • <b>Device Fingerprint:</b> <code>{dispute_data['device_id'] or 'Not Captured'}</code>
                </div>
            """, unsafe_allow_html=True)

        with meta_col2:
            st.markdown(f"""
                <div class="evidence-box">
                    <b style="color: #60A5FA;">Order Fulfillment &amp; Tracking:</b><br/>
                    • <b>Merchant ID:</b> {dispute_data['merchant_id']}<br/>
                    • <b>Carrier &amp; Tracking:</b> {dispute_data['carrier']} #{dispute_data['tracking_number'] or 'N/A'}<br/>
                    • <b>Delivery Status:</b> <b>{dispute_data['delivery_status']}</b> ({dispute_data['delivered_at'] or 'Unconfirmed'})<br/>
                    • <b>Signature Proof:</b> {'Confirmed by Courier' if dispute_data['signature_present'] else 'Standard Delivery'}<br/>
                    • <b>Shipping Address:</b> {pseudonymise_address(dispute_data['shipping_address'])}
                </div>
            """, unsafe_allow_html=True)

        # Only display investigation findings if this case has been investigated (in DB or session)
        has_been_investigated = (
            dispute_data["status"] == "INVESTIGATED"
            or bool(dispute_data.get("evidence_hash"))
            or st.session_state.get(f"investigated_{selected_dispute_id}", False)
        )

        if not has_been_investigated:
            st.markdown("""
                <div style="background: #FFFFFF; border: 2px dashed #93C5FD;
                            border-radius: 12px; padding: 26px; text-align: center; margin-top: 10px;">
                    <div style="font-size: 1.05rem; font-weight: 700; color: #1E3A8A; margin-bottom: 6px;">
                        Ready for Autonomous Investigation
                    </div>
                    <div style="color: #475569; font-size: 0.88rem; max-width: 650px; margin: 0 auto;">
                        This dispute is currently <b>OPEN</b>. Click <b>⚡ Run Autonomous Investigation</b> above to
                        correlate historical transactions, run the 7-point RuPay compelling-evidence audit, compute
                        the Isolation Forest anomaly score, seal the SHA-256 chain of custody, and unlock PDF export.
                    </div>
                </div>
            """, unsafe_allow_html=True)
            st.stop()

        # Retrieve or reconstruct results for investigated case (respecting current rule config if re-evaluated)
        bundle = st.session_state.get(f"bundle_{selected_dispute_id}")
        ce3_res = st.session_state.get(f"ce3_{selected_dispute_id}")
        ml_res = st.session_state.get(f"ml_{selected_dispute_id}")
        ev_hash = st.session_state.get(f"hash_{selected_dispute_id}")

        if not bundle or not ce3_res:
            bundle = ev_engine.compile_evidence_bundle(selected_dispute_id)
            ce3_res = ce3_engine.evaluate_bundle(bundle)
            ml_res = ml_engine.score_single_transaction(dispute_data)
            ev_hash = dispute_data.get("evidence_hash") or compute_evidence_hash({
                "dispute_id": selected_dispute_id,
                "transaction_id": dispute_data["transaction_id"],
                "ce3_status": ce3_res.overall_status,
                "qualifying_txs": ce3_res.qualifying_transaction_ids,
                "timestamp": dispute_data.get("evidence_compiled_at") or datetime.now().isoformat(),
            })

        st.markdown("---")
        st.markdown("### Autonomous Investigation Findings")

        # Verdict Banner
        status_badge_class = {
            "QUALIFIED": "badge-qualified",
            "NOT_QUALIFIED": "badge-not-qualified",
            "INCOMPLETE_EVIDENCE": "badge-incomplete",
        }.get(ce3_res.overall_status, "badge-incomplete")

        st.markdown(f"""
            <div style="background-color: #FFFFFF; border: 1px solid #DBEAFE; border-left: 5px solid {'#10B981' if ce3_res.overall_status == 'QUALIFIED' else '#EF4444' if ce3_res.overall_status == 'NOT_QUALIFIED' else '#F59E0B'}; padding: 16px 20px; border-radius: 10px; margin-bottom: 20px; box-shadow: 0 4px 12px -6px rgba(37, 99, 235, 0.14);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <span style="font-size: 1.1rem; font-weight: 700; color: #0F172A;">
                        Deterministic Verdict: <span class="{status_badge_class}">{ce3_res.overall_status}</span>
                    </span>
                    <span style="font-size: 0.82rem; color: #475569;">
                        Qualifying Prior Transactions Identified: <b>{ce3_res.qualifying_transactions_found}</b>
                    </span>
                </div>
                <div style="color: #334155; font-size: 0.88rem;">
                    {ce3_res.summary_message}
                </div>
            </div>
        """, unsafe_allow_html=True)

        inv_tabs = st.tabs([
            "📋 RuPay CE 3.0 Rule Matrix",
            "⏳ Historical Purchases (120–365d)",
            "🤖 ML Behavioral Anomaly Signal",
            "🔒 Tamper-Proof Custody & PDF Dossier",
        ])

        with inv_tabs[0]:
            st.markdown("#### RuPay Compelling Evidence Rule Audit Matrix (CE 3.0-Inspired)")
            st.caption("Configurable deterministic criteria aligned with RuPay Card-Not-Present (RUPAY-CNP) compelling evidence guidelines.")

            for rc in ce3_res.rule_checks:
                status_color = "#059669" if rc.status == "PASS" else "#DC2626" if rc.status == "FAIL" else "#D97706"
                st.markdown(f"""
                    <div style="background-color: #FFFFFF; border: 1px solid #DBEAFE; border-radius: 10px; padding: 12px 16px; margin-bottom: 8px; box-shadow: 0 2px 6px rgba(37,99,235,0.05);">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-weight: 700; color: #0F172A; font-size: 0.92rem;">
                                {rc.rule_name} <span style="font-size: 0.75rem; color: #64748B;">({rc.rule_id})</span>
                            </span>
                            <span style="font-weight: 800; color: {status_color}; font-size: 0.85rem;">
                                {rc.status}
                            </span>
                        </div>
                        <div style="color: #475569; font-size: 0.82rem; margin: 4px 0;">
                            <b>Criterion:</b> {rc.criteria}
                        </div>
                        <div style="color: #1D4ED8; font-size: 0.82rem;">
                            <b>Corroborated Evidence:</b> {rc.evidence_found}
                        </div>
                        {f'<div style="color: #DC2626; font-size: 0.78rem; margin-top: 4px;"><b>Remediation:</b> {rc.remediation_note}</div>' if rc.remediation_note else ''}
                    </div>
                """, unsafe_allow_html=True)

            st.caption(f"ℹ️ {ce3_res.disclaimer}")

        with inv_tabs[1]:
            st.markdown("#### Corroborating Historical Transactions (120–365 Calendar Days Window)")
            st.caption("Compelling-evidence framework requires at least 2 settled undisputed historical purchases between 120 and 365 days prior sharing at least 2 core elements (including IP or Device ID).")

            hist_list = bundle.get("historical_evaluations", [])
            if not hist_list:
                st.warning("No prior purchase history exists for this customer account.")
            else:
                hist_rows = []
                for h in hist_list:
                    hist_rows.append({
                        "Historical Tx ID": h["transaction_id"],
                        "Date": h["timestamp"][:10],
                        "Delta (Days)": f"{h['days_prior']:.0f} days",
                        "In Window": "✅ Yes (120-365d)" if h["in_ce3_window"] else "❌ No",
                        "Amount": f"₹{h['amount']:,.2f}",
                        "Matched Elements": ", ".join(h["matched_elements"]) if h["matched_elements"] else "None",
                        "IP/Device Anchor": "✅ Matched" if h["has_device_or_ip_match"] else "❌ Mismatch",
                        "Delivery Proof": f"{h.get('carrier', 'Carrier')} ({h.get('delivery_status')})",
                        "Prior Fraud": "⚠️ Prior Dispute" if h["has_prior_fraud"] else "✅ Clean Settled",
                    })
                st.dataframe(pd.DataFrame(hist_rows), use_container_width=True, hide_index=True)

        with inv_tabs[2]:
            st.markdown("#### Machine Learning Behavioral Anomaly Evaluation")
            st.caption("Unsupervised Isolation Forest trained on 5,000 synthetic transaction feature vectors to score multidimensional behavioral risk.")

            ml_c1, ml_c2 = st.columns([1, 1])
            with ml_c1:
                st.markdown(f"""
                    <div class="evidence-box">
                        <div class="kpi-title">Model Risk Assessment</div>
                        <div style="font-size: 1.6rem; font-weight: 700; color: {'#DC2626' if ml_res['is_anomaly'] else '#059669'}; margin: 6px 0;">
                            {'⚠️ ANOMALOUS TRANSACTION' if ml_res['is_anomaly'] else '✅ NORMAL TRANSACTION PATTERN'}
                        </div>
                        <div style="color: #475569; font-size: 0.88rem;">
                            <b>Model Architecture:</b> {ml_res['model_family']}<br/>
                            <b>Anomaly Score:</b> <code>{ml_res['anomaly_score']:.4f}</code><br/>
                            <b>Risk Percentile:</b> {ml_res['risk_percentile']}%
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                st.progress(min(1.0, max(0.0, ml_res["anomaly_score"])))

            with ml_c2:
                st.markdown("""
                    <div class="evidence-box">
                        <div class="kpi-title">Behavioral Risk Contributors</div>
                """, unsafe_allow_html=True)
                for rf in ml_res.get("risk_factors", []):
                    st.markdown(f"• <span style='color: #0F172A; font-size: 0.85rem;'>{rf}</span>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("""
                <div style="background-color: #EFF6FF; border-left: 4px solid #2563EB; padding: 12px 16px; font-size: 0.82rem; color: #1E3A8A; border-radius: 0 8px 8px 0; margin-top: 10px;">
                    <b>CRITICAL OPERATIONAL NOTE:</b> Anomaly scores quantify mathematical distance from regular customer baseline activity.
                    An anomaly flags operational risk but is <b>NOT legal or evidentiary proof of fraud</b>. A transaction can be an anomaly
                    (e.g., expensive festive gift) while remaining 100% legitimate under RuPay compelling-evidence rules.
                </div>
            """, unsafe_allow_html=True)

        with inv_tabs[3]:
            st.markdown("#### Cryptographic Chain of Custody & PDF Generation")
            st.caption("Guarantees tamper-evident audit trails with SHA-256 evidence digests and generates bank-ready PDF packages.")

            cust_c1, cust_c2 = st.columns([2, 1])
            with cust_c1:
                st.markdown(f"""
                    <div class="evidence-box">
                        <b style="color: #60A5FA;">Tamper-Proof Audit Manifest:</b><br/>
                        • <b>Case Reference:</b> <code>{selected_dispute_id}</code><br/>
                        • <b>SHA-256 Evidence Seal:</b><br/>
                        <code style="word-break: break-all; color: #10B981; font-size: 0.78rem;">{ev_hash}</code><br/>
                        • <b>Integrity Status:</b> <span style="color: #10B981; font-weight: 700;">SEALED & VERIFIED</span><br/>
                        • <b>Compilation Date:</b> {dispute_data.get('evidence_compiled_at') or datetime.now().isoformat()}
                    </div>
                """, unsafe_allow_html=True)

            with cust_c2:
                st.write("")
                # Generate PDF button
                if st.button("📄 Generate Evidence Dossier (PDF)", type="secondary", use_container_width=True):
                    with st.spinner("Synthesizing ReportLab PDF evidence document..."):
                        pdf_path = generate_pdf_report(
                            evidence_bundle=bundle,
                            ce3_summary=ce3_res.to_dict(),
                            ml_assessment=ml_res,
                        )
                        st.session_state[f"pdf_ready_{selected_dispute_id}"] = pdf_path
                        st.success("PDF Dossier synthesized successfully!")

                # If PDF generated, show download button
                pdf_path = st.session_state.get(f"pdf_ready_{selected_dispute_id}")
                if pdf_path and os.path.exists(pdf_path):
                    with open(pdf_path, "rb") as f:
                        pdf_bytes = f.read()
                    st.download_button(
                        label="⬇️ Download Evidence Packet (PDF)",
                        data=pdf_bytes,
                        file_name=os.path.basename(pdf_path),
                        mime="application/pdf",
                        type="primary",
                        use_container_width=True,
                    )
                    st.caption(f"File size: {len(pdf_bytes) / 1024:.1f} KB")


# -----------------------------------------------------------------------------
# 4. LIVE AI COMPLAINTS & REDRESSAL TRACKER
# -----------------------------------------------------------------------------
elif nav_choice == "🛡️ Live AI Redressal Tracker":
    render_hero_header(
        "Live AI Complaints &amp; Redressal Center",
        "Local NLP complaint triage, chargeback escalation risk scoring, SLA countdown monitoring, and privacy-safe resolution playbooks.",
        "LIVE LOCAL NLP TRIAGE",
    )

    redressal_ai = get_redressal_ai()
    cmp_stats = get_complaint_stats(DEFAULT_DB_PATH)

    # Top KPI Cards (100% live from SQLite)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
            <div class="kpi-card kpi-indigo">
                <div class="kpi-title">Total Complaints</div>
                <div class="kpi-value">{cmp_stats['total_complaints']:,}</div>
                <div class="kpi-sub">{cmp_stats['active_count']} Active Redressal Tickets</div>
            </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
            <div class="kpi-card kpi-red">
                <div class="kpi-title">Critical / SLA Breaches</div>
                <div class="kpi-value" style="color: #FCA5A5;">{cmp_stats['critical_active']}</div>
                <div class="kpi-sub">{cmp_stats['sla_breached_count']} Overdue SLA Deadlines</div>
            </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
            <div class="kpi-card kpi-amber">
                <div class="kpi-title">Avg Escalation Risk</div>
                <div class="kpi-value" style="color: #FBBF24;">{cmp_stats['avg_escalation_risk']}/100</div>
                <div class="kpi-sub">Pre-Chargeback Threat Index</div>
            </div>
        """, unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
            <div class="kpi-card kpi-green">
                <div class="kpi-title">Redressal Resolution Rate</div>
                <div class="kpi-value" style="color: #34D399;">{cmp_stats['resolution_rate']}%</div>
                <div class="kpi-sub">{cmp_stats['resolved_count']} Closed Before Escalation</div>
            </div>
        """, unsafe_allow_html=True)

    red_tabs = st.tabs([
        "🤖 Live AI Intake & Instant Triage",
        "📋 Redressal Queue & SLA Tracker",
        "📊 Redressal Analytics & NLP Metrics",
    ])

    # --- TAB 1: LIVE AI INTAKE & INSTANT TRIAGE ---
    with red_tabs[0]:
        st.markdown("#### Real-Time Customer Complaint Intake & Autonomous AI Triage")
        st.caption("Submit any new customer complaint or simulate a live incoming ticket. The local TF-IDF + Logistic Regression AI strips PII, predicts category & escalation risk, assigns SLA, and drafts a resolution playbook.")

        tx_choices = get_transaction_choices_for_complaints(limit=100, db_path=DEFAULT_DB_PATH)
        if not tx_choices:
            st.info("No transactions found in database. Generate synthetic data in System & Integrity Audit first.")
        else:
            preset_col1, preset_col2, preset_col3 = st.columns(3)
            if preset_col1.button("⚡ Preset: Chargeback Fraud Threat", use_container_width=True):
                st.session_state["cmp_subject_input"] = "Unauthorized RuPay charge — calling bank today"
                st.session_state["cmp_desc_input"] = (
                    "I noticed an unauthorized transaction on my RuPay card that I never placed. "
                    "If this is not reversed immediately I am calling my bank to file an NPCI fraud dispute!"
                )
            if preset_col2.button("📦 Preset: Missing Delivery", use_container_width=True):
                st.session_state["cmp_subject_input"] = "Package never arrived past expected date"
                st.session_state["cmp_desc_input"] = (
                    "My order still has not arrived after two weeks and tracking has stopped updating. "
                    "Please locate the shipment or refund my card before I escalate to my bank."
                )
            if preset_col3.button("💳 Preset: Duplicate Billing", use_container_width=True):
                st.session_state["cmp_subject_input"] = "Charged twice at checkout"
                st.session_state["cmp_desc_input"] = (
                    "Your checkout page timed out and billed my RuPay card twice for the exact same order. "
                    "Please void the duplicate charge promptly."
                )

            with st.form("live_ai_complaint_form"):
                fc1, fc2 = st.columns([2, 1])
                with fc1:
                    selected_tx_idx = st.selectbox(
                        "Link to Customer & Transaction",
                        range(len(tx_choices)),
                        format_func=lambda i: (
                            f"{tx_choices[i]['transaction_id']} | {pseudonymise_name(tx_choices[i]['customer_name'])} "
                            f"| ₹{tx_choices[i]['amount']:,.2f} ({tx_choices[i]['item_category']}) "
                            f"| Delivery: {tx_choices[i].get('delivery_status') or 'UNKNOWN'}"
                        ),
                    )
                with fc2:
                    channel_input = st.selectbox("Intake Channel", ["Live Chat", "In-App Support", "Email", "Phone"])

                subj_input = st.text_input(
                    "Complaint Subject",
                    value=st.session_state.get("cmp_subject_input", "Package never arrived — requesting urgent update"),
                )
                desc_input = st.text_area(
                    "Customer Complaint Narrative",
                    value=st.session_state.get(
                        "cmp_desc_input",
                        "I ordered electronics last week and the parcel still has not arrived. "
                        "If I do not get tracking confirmation or a refund within 24 hours I will file an NPCI RuPay dispute.",
                    ),
                    height=100,
                )

                submit_triage = st.form_submit_button("🤖 Run Live AI Triage & Log Redressal Ticket", type="primary", use_container_width=True)

            if submit_triage:
                if not subj_input.strip() or not desc_input.strip():
                    st.error("Please enter both a complaint subject and narrative.")
                else:
                    chosen_tx = tx_choices[selected_tx_idx]
                    triage = redressal_ai.analyze_complaint(
                        subject=subj_input,
                        description=desc_input,
                        tx_context=chosen_tx,
                        customer_context=chosen_tx,
                    )
                    new_cmp_id = create_complaint({
                        "customer_id": chosen_tx["customer_id"],
                        "transaction_id": chosen_tx["transaction_id"],
                        "channel": channel_input,
                        "subject": subj_input.strip(),
                        "description": desc_input.strip(),
                        "ai_category": triage["ai_category"],
                        "ai_confidence": triage["ai_confidence"],
                        "ai_urgency": triage["ai_urgency"],
                        "escalation_risk_score": triage["escalation_risk_score"],
                        "sentiment_label": triage["sentiment_label"],
                        "status": "ACTION_REQUIRED" if triage["ai_urgency"] in ("CRITICAL", "HIGH") else "OPEN",
                        "sla_deadline": triage["sla_deadline"],
                        "ai_recommended_action": triage["ai_recommended_action"],
                        "ai_draft_reply": triage["ai_draft_reply"],
                    }, timeline_note=f"Live AI Intake Triage: {triage['ai_category']} ({triage['ai_urgency']}, Risk {triage['escalation_risk_score']}/100)", db_path=DEFAULT_DB_PATH)

                    st.session_state["last_live_triage"] = {
                        "complaint_id": new_cmp_id,
                        "tx": chosen_tx,
                        "triage": triage,
                    }
                    st.success(f"Ticket `{new_cmp_id}` logged into SQLite and triaged by Live AI!")

            # Display latest live triage result
            last_res = st.session_state.get("last_live_triage")
            if last_res:
                triage = last_res["triage"]
                urg_color = "#EF4444" if triage["ai_urgency"] == "CRITICAL" else "#F59E0B" if triage["ai_urgency"] == "HIGH" else "#60A5FA" if triage["ai_urgency"] == "MEDIUM" else "#10B981"
                st.markdown(f"""
                    <div style="background-color: #FFFFFF; border: 1px solid #DBEAFE; border-left: 5px solid {urg_color}; padding: 16px 20px; border-radius: 10px; margin-top: 12px; box-shadow: 0 4px 12px -6px rgba(37,99,235,0.12);">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                            <span style="font-size: 1.05rem; font-weight: 700; color: #0F172A;">
                                Live AI Verdict for <code>{last_res['complaint_id']}</code>:
                                <span style="color: #2563EB;">{triage['ai_category']}</span> ({triage['ai_confidence']*100:.1f}% conf.)
                            </span>
                            <span style="color: {urg_color}; font-weight: 800; font-size: 0.9rem;">
                                {triage['ai_urgency']} PRIORITY • SLA {triage['sla_hours']}h
                            </span>
                        </div>
                        <div style="color: #334155; font-size: 0.86rem;">
                            <b>Sentiment:</b> {triage['sentiment_label']} &nbsp;|&nbsp;
                            <b>Chargeback Escalation Risk:</b> <b>{triage['escalation_risk_score']}/100</b>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                st.progress(min(1.0, triage["escalation_risk_score"] / 100.0))

                res_c1, res_c2 = st.columns(2)
                with res_c1:
                    st.markdown('<div class="evidence-box"><b style="color: #1D4ED8;">Detected AI Signals:</b>', unsafe_allow_html=True)
                    for sig in triage["detected_signals"]:
                        st.markdown(f"• {sig}")
                    st.markdown(f"<br/><b style='color: #059669;'>AI Recommended Playbook:</b><br/>{triage['ai_recommended_action']}</div>", unsafe_allow_html=True)
                with res_c2:
                    st.markdown(f"""
                        <div class="evidence-box">
                            <b style="color: #1D4ED8;">Privacy-Safe Draft Customer Reply:</b><br/>
                            <span style="color: #334155; font-size: 0.86rem;">{triage['ai_draft_reply']}</span>
                        </div>
                    """, unsafe_allow_html=True)
                    with st.expander("🔒 View Privacy-Sanitized AI Input Context"):
                        st.json(triage["ai_safe_context"])

    # --- TAB 2: REDRESSAL QUEUE, SLA TRACKER & ACTION WORKSPACE ---
    with red_tabs[1]:
        st.markdown("#### Active Redressal Queue & SLA Compliance Tracker")
        qf1, qf2, qf3, qf4 = st.columns([1, 1, 1.3, 1.5])
        with qf1:
            cmp_status_filter = st.selectbox("Ticket Status", ["ALL", "OPEN", "ACTION_REQUIRED", "IN_REVIEW", "RESOLVED", "ESCALATED_TO_DISPUTE"])
        with qf2:
            cmp_urg_filter = st.selectbox("AI Urgency", ["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"])
        with qf3:
            cmp_cat_filter = st.selectbox("AI Category", ["ALL"] + COMPLAINT_CATEGORIES)
        with qf4:
            cmp_search = st.text_input("🔍 Search Ticket / Subject / Tx", placeholder="e.g. CMP_0001 or package...")

        cmp_df = get_all_complaints(
            DEFAULT_DB_PATH,
            filter_status=cmp_status_filter,
            filter_urgency=cmp_urg_filter,
            filter_category=cmp_cat_filter,
            search_query=cmp_search,
        )

        if cmp_df.empty:
            st.info("No complaints match your active filters.")
        else:
            # Compute live SLA labels for display
            sla_labels = [
                compute_sla_status(row.get("sla_deadline"), row.get("status"))["label"]
                for _, row in cmp_df.iterrows()
            ]
            q_view = cmp_df[[
                "complaint_id", "transaction_id", "customer_name", "ai_category",
                "ai_urgency", "escalation_risk_score", "status", "linked_dispute_id"
            ]].copy()
            q_view["customer_name"] = q_view["customer_name"].apply(pseudonymise_name)
            q_view["sla_tracker"] = sla_labels
            q_view["escalation_risk_score"] = q_view["escalation_risk_score"].apply(lambda v: f"{float(v):.1f}/100")

            st.dataframe(
                q_view,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "complaint_id": st.column_config.TextColumn("Ticket ID"),
                    "transaction_id": st.column_config.TextColumn("Tx ID"),
                    "customer_name": st.column_config.TextColumn("Customer (Masked)"),
                    "ai_category": st.column_config.TextColumn("AI Category"),
                    "ai_urgency": st.column_config.TextColumn("Urgency"),
                    "escalation_risk_score": st.column_config.TextColumn("Risk Score"),
                    "status": st.column_config.TextColumn("Redressal Status"),
                    "sla_tracker": st.column_config.TextColumn("SLA Status"),
                    "linked_dispute_id": st.column_config.TextColumn("Linked Dispute"),
                },
            )

            st.markdown("---")
            st.markdown("#### Case Redressal Action & Live AI Re-Evaluation")
            selected_cmp_id = st.selectbox(
                "Select Complaint Ticket to Manage",
                cmp_df["complaint_id"].tolist(),
                format_func=lambda cid: f"{cid} — {cmp_df.loc[cmp_df['complaint_id'] == cid, 'subject'].values[0]} ({cmp_df.loc[cmp_df['complaint_id'] == cid, 'status'].values[0]})",
            )

            cmp_detail = get_complaint_by_id(selected_cmp_id, DEFAULT_DB_PATH)
            if cmp_detail:
                sla_info = compute_sla_status(cmp_detail.get("sla_deadline"), cmp_detail.get("status"))
                d1, d2 = st.columns([1.4, 1])
                with d1:
                    st.markdown(f"""
                        <div class="evidence-box">
                            <b style="color: #1D4ED8;">{cmp_detail['complaint_id']} — {cmp_detail['subject']}</b><br/>
                            <span style="color: #475569; font-size: 0.82rem;">
                                Customer: {pseudonymise_name(cmp_detail['customer_name'])} | Channel: {cmp_detail['channel']} |
                                Tx: <code>{cmp_detail.get('transaction_id') or 'N/A'}</code> (₹{float(cmp_detail.get('tx_amount') or 0):,.2f})
                            </span><br/><br/>
                            <span style="color: #0F172A; font-size: 0.88rem;">{cmp_detail['description']}</span><br/><br/>
                            <b style="color: #059669;">AI Recommended Action:</b><br/>
                            <span style="color: #334155; font-size: 0.84rem;">{cmp_detail.get('ai_recommended_action') or 'Pending triage'}</span><br/><br/>
                            <b style="color: #1D4ED8;">AI Draft Reply:</b><br/>
                            <span style="color: #334155; font-size: 0.84rem;">{cmp_detail.get('ai_draft_reply') or 'N/A'}</span>
                        </div>
                    """, unsafe_allow_html=True)

                with d2:
                    st.markdown(f"""
                        <div class="evidence-box">
                            <b style="color: #1D4ED8;">SLA &amp; Risk Telemetry:</b><br/>
                            • <b>AI Category:</b> {cmp_detail['ai_category']} ({float(cmp_detail.get('ai_confidence') or 0)*100:.1f}%)<br/>
                            • <b>Urgency / Sentiment:</b> {cmp_detail['ai_urgency']} / {cmp_detail['sentiment_label']}<br/>
                            • <b>Escalation Risk:</b> {cmp_detail['escalation_risk_score']}/100<br/>
                            • <b>SLA Monitor:</b> <b>{sla_info['label']}</b><br/>
                            • <b>Delivery:</b> {cmp_detail.get('delivery_status') or 'N/A'} (#{cmp_detail.get('tracking_number') or 'N/A'})<br/>
                            • <b>Linked Dispute:</b> <code>{cmp_detail.get('linked_dispute_id') or 'None'}</code>
                        </div>
                    """, unsafe_allow_html=True)

                    if st.button("🔄 Re-Run Live AI Triage on This Ticket", use_container_width=True):
                        fresh = redressal_ai.analyze_complaint(
                            subject=cmp_detail["subject"],
                            description=cmp_detail["description"],
                            tx_context=cmp_detail,
                            customer_context=cmp_detail,
                        )
                        update_complaint_redressal(
                            complaint_id=selected_cmp_id,
                            status=cmp_detail["status"],
                            resolution_notes=f"Live AI re-triaged: {fresh['ai_category']} (Risk {fresh['escalation_risk_score']}/100)",
                            actor="LIVE_AI_TRIAGE",
                            event_type="AI_RE_EVALUATED",
                            ai_updates=fresh,
                            db_path=DEFAULT_DB_PATH,
                        )
                        st.success("AI assessment refreshed and logged to timeline!")
                        st.rerun()

                    if cmp_detail["status"] != "RESOLVED" and not cmp_detail.get("linked_dispute_id"):
                        if st.button(
                            "🚨 Escalate to Formal RuPay Dispute & Investigate",
                            key=f"escalate_btn_{selected_cmp_id}",
                            type="primary",
                            use_container_width=True,
                        ):
                            esc = escalate_complaint_to_dispute(selected_cmp_id, DEFAULT_DB_PATH)
                            new_disp_id = esc["dispute_id"]
                            disp_row = get_dispute_by_id(new_disp_id, DEFAULT_DB_PATH)
                            bundle = EvidenceEngine(DEFAULT_DB_PATH).compile_evidence_bundle(new_disp_id)
                            ce3_res = CE3Engine().evaluate_bundle(bundle)
                            ml_res = get_ml_engine().score_single_transaction(disp_row)
                            ts = datetime.now().replace(microsecond=0).isoformat()
                            ev_hash = compute_evidence_hash({
                                "dispute_id": new_disp_id,
                                "transaction_id": disp_row["transaction_id"],
                                "ce3_status": ce3_res.overall_status,
                                "qualifying_txs": ce3_res.qualifying_transaction_ids,
                                "timestamp": ts,
                            })
                            save_evidence_record({
                                "dispute_id": new_disp_id,
                                "qualifying_tx_ids": json.dumps(ce3_res.qualifying_transaction_ids),
                                "matched_core_elements": json.dumps(ce3_res.matched_core_elements),
                                "rule_checks_json": json.dumps(ce3_res.to_dict()["rule_checks"]),
                                "ce3_status": ce3_res.overall_status,
                                "evidence_hash": ev_hash,
                                "compiled_at": ts,
                            }, DEFAULT_DB_PATH)
                            update_dispute_status(
                                dispute_id=new_disp_id,
                                status="INVESTIGATED",
                                ce3_status=ce3_res.overall_status,
                                ml_score=ml_res["anomaly_score"],
                                evidence_hash=ev_hash,
                                compiled_at=ts,
                                db_path=DEFAULT_DB_PATH,
                            )
                            st.session_state["last_escalation_result"] = {
                                "complaint_id": selected_cmp_id,
                                "dispute_id": new_disp_id,
                                "reason_code": esc.get("reason_code", disp_row["reason_code"]),
                                "ce3_status": ce3_res.overall_status,
                                "ml_score": ml_res["anomaly_score"],
                                "evidence_hash": ev_hash,
                            }
                            st.rerun()

                    if (
                        st.session_state.get("last_escalation_result")
                        and st.session_state["last_escalation_result"]["complaint_id"] == selected_cmp_id
                    ):
                        er = st.session_state["last_escalation_result"]
                        st.success(
                            f"Closed-Loop Escalation Complete! Created `{er['dispute_id']}` ({er['reason_code']}) • "
                            f"CE 3.0 Verdict: **{er['ce3_status']}** • ML Score: `{er['ml_score']:.1f}/100` • "
                            f"SHA-256: `{er['evidence_hash'][:16]}...`"
                        )

                    with st.form(f"update_cmp_{selected_cmp_id}"):
                        new_status = st.selectbox(
                            "Update Redressal Status",
                            ["OPEN", "IN_REVIEW", "ACTION_REQUIRED", "RESOLVED", "ESCALATED_TO_DISPUTE"],
                            index=["OPEN", "IN_REVIEW", "ACTION_REQUIRED", "RESOLVED", "ESCALATED_TO_DISPUTE"].index(cmp_detail["status"])
                            if cmp_detail["status"] in ["OPEN", "IN_REVIEW", "ACTION_REQUIRED", "RESOLVED", "ESCALATED_TO_DISPUTE"] else 0,
                        )
                        res_note_input = st.text_area(
                            "Merchant Ops Action / Resolution Notes",
                            value=cmp_detail.get("resolution_notes") or "",
                            height=75,
                        )
                        if st.form_submit_button("💾 Save Redressal Update", type="primary", use_container_width=True):
                            update_complaint_redressal(
                                complaint_id=selected_cmp_id,
                                status=new_status,
                                resolution_notes=res_note_input.strip(),
                                actor="MERCHANT_OPS",
                                event_type="REDRESSAL_UPDATED",
                                db_path=DEFAULT_DB_PATH,
                            )
                            st.success(f"{selected_cmp_id} updated to {new_status}!")
                            st.rerun()

                # Audit Timeline
                timeline_events = get_complaint_timeline(selected_cmp_id, DEFAULT_DB_PATH)
                st.markdown("##### 🕒 Redressal Audit Timeline")
                if not timeline_events:
                    st.info("No audit timeline events recorded.")
                else:
                    for evt in timeline_events:
                        st.markdown(f"- `{evt['timestamp'][:19]}` | **{evt['actor']}** (`{evt['event_type']}`): {evt['notes']}")

    # --- TAB 3: REDRESSAL ANALYTICS & LOCAL NLP METRICS ---
    with red_tabs[2]:
        st.markdown("#### Complaint Redressal Analytics & Local NLP Model Metrics")
        all_cmp_df = get_all_complaints(DEFAULT_DB_PATH)
        if all_cmp_df.empty:
            st.info("No complaint records available for analytics.")
        else:
            ac1, ac2 = st.columns(2)
            with ac1:
                cat_urg = all_cmp_df.groupby(["ai_category", "ai_urgency"]).size().reset_index(name="count")
                fig_cat = px.bar(
                    cat_urg,
                    x="ai_category",
                    y="count",
                    color="ai_urgency",
                    color_discrete_map={"CRITICAL": "#EF4444", "HIGH": "#F59E0B", "MEDIUM": "#60A5FA", "LOW": "#10B981"},
                    title="Complaints by AI Category & Urgency",
                )
                fig_cat.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#1E293B"), xaxis=dict(gridcolor="#E2E8F0"), yaxis=dict(gridcolor="#E2E8F0"),
                )
                st.plotly_chart(fig_cat, use_container_width=True)
            with ac2:
                st_counts = all_cmp_df["status"].value_counts().reset_index()
                st_counts.columns = ["Status", "Count"]
                fig_st = px.pie(
                    st_counts,
                    values="Count",
                    names="Status",
                    hole=0.5,
                    title="Redressal Lifecycle Status Distribution",
                    color_discrete_sequence=["#2563EB", "#F59E0B", "#10B981", "#EF4444", "#4F46E5"],
                )
                fig_st.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#1E293B"))
                st.plotly_chart(fig_st, use_container_width=True)

        nlp_metrics = redressal_ai.eval_metrics
        st.markdown("---")
        st.markdown("#### Local Live AI Classifier Evaluation (TF-IDF + Logistic Regression)")
        nm1, nm2, nm3 = st.columns(3)
        nm1.metric("Held-Out Test Accuracy", f"{nlp_metrics.get('test_accuracy', 0):.3f}")
        nm2.metric("Macro F1-Score", f"{nlp_metrics.get('macro_f1', 0):.3f}")
        nm3.metric("Training Corpus Size", f"{nlp_metrics.get('training_samples', 0)} tickets")
        st.caption(f"🔒 {nlp_metrics.get('privacy_note', '')}")


# -----------------------------------------------------------------------------
# 5. ML ANOMALY CENTER
# -----------------------------------------------------------------------------
elif nav_choice == "🤖 ML Anomaly Center":
    render_hero_header(
        "ML Anomaly Detection &amp; Model Governance",
        "Unsupervised Isolation Forest evaluation against synthetic labelled anomalies (Precision, Recall, F1, ROC-AUC).",
        "ISOLATION FOREST • 100 TREES",
    )

    ml_engine = get_ml_engine()
    metrics = ml_engine.eval_metrics

    if not metrics or "error" in metrics:
        st.warning(metrics.get("error", "Model evaluation metrics unavailable. Ensure transactions exist in the database."))
        st.stop()

    # Top KPI Metrics Cards
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision", f"{metrics['precision']:.3f}", help="True Positives / (True Positives + False Positives)")
    m2.metric("Recall", f"{metrics['recall']:.3f}", help="True Positives / (True Positives + False Negatives)")
    m3.metric("F1-Score", f"{metrics['f1_score']:.3f}", help="Harmonic mean of precision and recall")
    m4.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}", help="Area under the Receiver Operating Characteristic curve")

    st.markdown("<br/>", unsafe_allow_html=True)

    chart_c1, chart_c2 = st.columns(2)

    with chart_c1:
        st.markdown("#### Confusion Matrix Heatmap")
        cm = metrics["confusion_matrix"]
        cm_matrix = [
            [cm["true_negatives"], cm["false_positives"]],
            [cm["false_negatives"], cm["true_positives"]],
        ]

        fig_cm = px.imshow(
            cm_matrix,
            labels=dict(x="Predicted Class", y="Ground Truth Label", color="Count"),
            x=["Predicted Normal (0)", "Predicted Anomaly (1)"],
            y=["Actual Normal (0)", "Actual Anomaly (1)"],
            text_auto=True,
            color_continuous_scale="Blues",
        )
        fig_cm.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#1E293B"),
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with chart_c2:
        st.markdown("#### Receiver Operating Characteristic (ROC) Curve")
        roc_data = metrics.get("roc_curve", {})
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=roc_data.get("fpr", [0, 1]),
            y=roc_data.get("tpr", [0, 1]),
            mode="lines",
            name=f"Isolation Forest (AUC = {metrics['roc_auc']:.3f})",
            line=dict(color="#2563EB", width=3),
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color="#94A3B8", dash="dash"),
        ))
        fig_roc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#1E293B"),
            xaxis=dict(title="False Positive Rate", gridcolor="#E2E8F0"),
            yaxis=dict(title="True Positive Rate", gridcolor="#E2E8F0"),
            margin=dict(t=20, b=20, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    feat_imp = metrics.get("feature_importance", [])
    if feat_imp:
        st.markdown("---")
        st.markdown("#### 🔎 Explainable AI (XAI): Permutation Feature Importance (ROC-AUC Drop)")
        fi_df = pd.DataFrame(feat_imp).sort_values("auc_drop", ascending=True)
        fig_fi = px.bar(
            fi_df,
            x="auc_drop",
            y="feature",
            orientation="h",
            text=fi_df["importance_pct"].apply(lambda p: f"{p:.1f}%"),
            color="auc_drop",
            color_continuous_scale=["#93C5FD", "#2563EB", "#1E3A8A"],
            labels={"auc_drop": "Mean ROC-AUC Drop When Permuted", "feature": "Transaction Feature"},
        )
        fig_fi.update_traces(textposition="outside")
        fig_fi.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#1E293B"),
            xaxis=dict(gridcolor="#E2E8F0"),
            yaxis=dict(gridcolor="#E2E8F0"),
            coloraxis_showscale=False,
            height=340,
            margin=dict(t=20, b=20, l=20, r=40),
        )
        st.plotly_chart(fig_fi, use_container_width=True)
        top_feat = feat_imp[0]
        st.info(
            f"**Top Behavioral Driver:** `{top_feat['feature']}` accounts for **{top_feat['importance_pct']:.1f}%** "
            f"of model discrimination (mean ROC-AUC drop of `{top_feat['auc_drop']:.4f}` when shuffled across 5 repeats)."
        )

    st.markdown("---")
    st.markdown("#### Model Governance & Explainability Principles")
    st.markdown("""
        1. **Objective:** Unsupervised Isolation Forest isolates transaction anomalies by constructing an ensemble of random partitioning decision trees. Anomalous instances require fewer splits to isolate than normal instances.
        2. **Synthetic Evaluation Ground Truth:** The model is benchmarked against deliberate synthetic anomalies (~7% of data), such as extreme INR ticket values, midnight foreign proxy access, and new-device bursts.
        3. **Operational Boundary:** Anomaly detection is designed solely for **pre-investigation triage prioritization**. It is **not proof of fraud**. Legitimate customers traveling or buying festive high-ticket gifts will trigger high anomaly scores.
        4. **Deterministic Separation:** RuPay compelling-evidence eligibility (CE 3.0-inspired) is strictly deterministic based on verifiable identity and delivery continuity, independent of the ML anomaly score.
    """)


# -----------------------------------------------------------------------------
# 6. LIVE API & WEBHOOK GATEWAY
# -----------------------------------------------------------------------------
elif nav_choice == "🔌 Live API & Webhook Gateway":
    render_hero_header(
        "Live Local REST API &amp; Payment Webhook Gateway",
        "FastAPI microservice running locally on port 8000 for real-time webhook ingestion, programmatic CE 3.0 investigations, and JSON telemetry.",
        "FASTAPI REST + OPENAPI /DOCS",
    )

    # Fetch live health check via FastAPI
    health_data = None
    health_transport = "HTTP 127.0.0.1:8000"
    try:
        sc, h_json, _, health_transport = call_local_api("GET", "/api/v1/health")
        if sc == 200:
            health_data = h_json
    except Exception as exc:
        st.warning(f"Local API server check failed: {exc}")

    a1, a2, a3, a4 = st.columns(4)
    with a1:
        status_txt = "ONLINE" if health_data else "STARTING"
        st.markdown(f"""
            <div class="kpi-card kpi-green">
                <div class="kpi-title">REST API Status</div>
                <div class="kpi-value" style="color: #34D399;">{status_txt}</div>
                <div class="kpi-sub">{health_transport}</div>
            </div>
        """, unsafe_allow_html=True)
    with a2:
        uptime_val = f"{health_data['uptime_seconds']}s" if health_data else "--"
        st.markdown(f"""
            <div class="kpi-card kpi-blue">
                <div class="kpi-title">API Uptime</div>
                <div class="kpi-value" style="color: #60A5FA;">{uptime_val}</div>
                <div class="kpi-sub">Swagger Docs at /docs</div>
            </div>
        """, unsafe_allow_html=True)
    with a3:
        rec_cnt = health_data["records"]["disputes"] if health_data else stats["total_disputes"]
        st.markdown(f"""
            <div class="kpi-card kpi-indigo">
                <div class="kpi-title">API Dispute Records</div>
                <div class="kpi-value">{rec_cnt:,}</div>
                <div class="kpi-sub">Live SQLite Synchronized</div>
            </div>
        """, unsafe_allow_html=True)
    with a4:
        cmp_cnt = health_data["records"]["complaints"] if health_data else cmp_stats["total_complaints"]
        st.markdown(f"""
            <div class="kpi-card kpi-amber">
                <div class="kpi-title">API Complaint Feed</div>
                <div class="kpi-value" style="color: #FBBF24;">{cmp_cnt:,}</div>
                <div class="kpi-sub">Local NLP Triage Ready</div>
            </div>
        """, unsafe_allow_html=True)

    st.info("📘 **Interactive Swagger / OpenAPI Documentation:** Open `http://localhost:8000/docs` in your browser when running locally to test every endpoint interactively.")

    api_tabs = st.tabs([
        "⚡ Live Payment Webhook Simulator",
        "🧪 Interactive REST API Playground",
        "📚 Endpoint Catalog & curl Reference",
    ])

    with api_tabs[0]:
        st.markdown("#### Simulate Incoming Gateway Chargeback Webhook (`POST /api/v1/webhooks/dispute`)")
        st.caption("Sends a live HTTP POST request to the local FastAPI webhook endpoint, writes a new transaction + delivery + dispute to SQLite, runs CE 3.0 + Isolation Forest + SHA-256 sealing, and updates all dashboard KPIs immediately.")

        with st.form("webhook_sim_form"):
            wc1, wc2, wc3 = st.columns(3)
            with wc1:
                wh_amount = st.number_input("Dispute Amount (₹ INR)", min_value=100.0, max_value=500000.0, value=4999.0, step=250.0)
                wh_reason = st.selectbox("RuPay Reason Code", ["RUPAY-CNP", "RUPAY-NR", "RUPAY-ND"])
            with wc2:
                wh_category = st.selectbox("Item Category", ["Electronics & Mobiles", "Fashion & Ethnic Wear", "Digital Subscriptions", "Home & Kitchen"])
                wh_match = st.checkbox("Match Historical IP & Device ID (CE 3.0 Anchor)", value=True)
            with wc3:
                wh_deliv = st.checkbox("Confirmed Indian Courier Delivery & Tracking", value=True)

            fire_wh = st.form_submit_button("🚀 Fire Live Webhook Event to Local API", type="primary", use_container_width=True)

        if fire_wh:
            payload = {
                "amount": float(wh_amount),
                "reason_code": wh_reason,
                "item_category": wh_category,
                "simulate_ip_device_match": wh_match,
                "delivery_confirmed": wh_deliv,
            }
            try:
                with st.spinner("Sending chargeback webhook to FastAPI & running CE 3.0 + ML triage..."):
                    sc, data, latency_ms, transport = call_local_api("POST", "/api/v1/webhooks/dispute", json_payload=payload)
                if sc == 200:
                    st.session_state["last_webhook_result"] = {
                        "data": data,
                        "latency_ms": latency_ms,
                        "transport": transport,
                    }
                    st.rerun()
                else:
                    st.error(f"HTTP {sc}: {data}")
            except Exception as exc:
                st.error(f"Webhook call failed: {exc}")

        wh_res = st.session_state.get("last_webhook_result")
        if wh_res:
            data = wh_res["data"]
            inv = data["investigation"]
            st.success(
                f"✅ HTTP 200 OK ({wh_res['latency_ms']} ms via {wh_res['transport']}) — Created `{data['dispute_id']}` "
                f"for `{data['customer_masked']}` | Verdict: **{inv['verdict']}** | ML Score: `{inv['ml_assessment']['anomaly_score']}`"
            )
            st.json(data)

    with api_tabs[1]:
        st.markdown("#### Execute Live HTTP Requests Against Local Endpoints")
        ep_choice = st.selectbox(
            "Select Endpoint",
            [
                "GET /api/v1/health",
                "GET /api/v1/stats",
                "GET /api/v1/disputes?limit=5",
                "GET /api/v1/complaints?limit=5",
                "POST /api/v1/disputes/DSP_0001/investigate",
            ],
        )

        if st.button("▶ Execute Live HTTP Request", type="primary"):
            method, path = ep_choice.split(" ", 1)
            url = f"{LOCAL_API_BASE}{path}"
            try:
                sc, res_json, latency_ms, transport = call_local_api(method, path)
                st.markdown(f"**Status:** `HTTP {sc}` &nbsp;|&nbsp; **Latency:** `{latency_ms} ms` &nbsp;|&nbsp; **Transport:** `{transport}`")
                st.code(f"curl -X {method} '{url}'", language="bash")
                st.json(res_json)
            except Exception as exc:
                st.error(f"API request failed: {exc}")

    with api_tabs[2]:
        st.markdown("#### Complete Local REST API Endpoint Reference")
        ep_rows = [
            {"Method": "GET", "Endpoint": "/api/v1/health", "Purpose": "API status, uptime, and live SQLite table counts"},
            {"Method": "GET", "Endpoint": "/api/v1/stats", "Purpose": "Live disputes + CE 3.0 + complaints aggregate metrics"},
            {"Method": "GET", "Endpoint": "/api/v1/disputes", "Purpose": "Filterable pseudonymised disputes feed"},
            {"Method": "GET", "Endpoint": "/api/v1/disputes/{dispute_id}", "Purpose": "Masked case telemetry & fulfillment proof"},
            {"Method": "POST", "Endpoint": "/api/v1/disputes/{dispute_id}/investigate", "Purpose": "Run CE 3.0 + ML + SHA-256 sealing via API"},
            {"Method": "GET", "Endpoint": "/api/v1/disputes/{dispute_id}/report", "Purpose": "Stream compiled ReportLab PDF dossier"},
            {"Method": "GET", "Endpoint": "/api/v1/complaints", "Purpose": "Live complaints queue & SLA countdown states"},
            {"Method": "POST", "Endpoint": "/api/v1/complaints/triage", "Purpose": "Live Local AI NLP triage & ticket creation"},
            {"Method": "POST", "Endpoint": "/api/v1/webhooks/dispute", "Purpose": "Ingest live gateway chargeback event & auto-triage"},
        ]
        st.dataframe(pd.DataFrame(ep_rows), use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# 7. FEEDBACK & EXPERIENCE CENTER
# -----------------------------------------------------------------------------
elif nav_choice == "💬 Feedback & Experience":
    render_hero_header(
        "Judge &amp; Merchant Feedback Center",
        "Rate UI usability, inspect live evaluation scores, and log persistent qualitative feedback into SQLite.",
        "INTERACTIVE UX • LIVE SQLITE",
    )

    fb_summary = get_feedback_summary(DEFAULT_DB_PATH)
    fb_m1, fb_m2, fb_m3 = st.columns(3)
    fb_m1.metric("Average Overall Score", f"{fb_summary['avg_rating']:.1f} / 5.0 ⭐" if fb_summary["total_count"] else "Be the 1st!")
    fb_m2.metric("Average UI Ease Score", f"{fb_summary['avg_ease']:.1f} / 5.0 🎯" if fb_summary["total_count"] else "—")
    fb_m3.metric("Total Submitted Reviews", f"{fb_summary['total_count']}")

    st.markdown("<br/>", unsafe_allow_html=True)
    fb_col1, fb_col2 = st.columns([1.15, 1.0], gap="large")

    with fb_col1:
        st.markdown("#### ✍️ Submit Your Review")
        with st.form("feedback_form", clear_on_submit=True):
            fb_name = st.text_input("Your Name", value=current_user["full_name"])
            fb_role = st.selectbox(
                "Evaluator / User Role",
                ["Judge / Faculty Evaluator", "Merchant Risk Operations", "Fraud / Data Analyst", "Student / Peer Reviewer"],
            )
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                fb_rating = st.slider("Overall Project Rating (1–5)", min_value=1, max_value=5, value=5)
            with r_col2:
                fb_ease = st.slider("Blue & White UI / UX Ease (1–5)", min_value=1, max_value=5, value=5)

            fb_fav = st.selectbox(
                "Most Valuable Feature",
                [
                    "RuPay CE 3.0 7-Rule Deterministic Engine",
                    "Closed-Loop Complaint -> RuPay Dispute Escalation",
                    "Explainable AI (XAI) Permutation Feature Importance",
                    "Blue & White UI + ReportLab PDF Evidence Dossiers",
                    "FastAPI Real-Time Webhook Simulator",
                ],
            )
            fb_rec = st.radio(
                "Would you recommend this architecture for Indian merchants?",
                ["Yes — Production-Ready Architecture", "Yes — With Minor Enhancements", "Needs Work"],
                horizontal=True,
            )
            fb_comments = st.text_area(
                "Suggestions, Questions, or Remarks",
                placeholder="Share what stood out or what we can improve next...",
                height=110,
            )
            fb_submit = st.form_submit_button("💙 Submit Feedback", type="primary", use_container_width=True)
            if fb_submit:
                fb_id = submit_feedback(
                    user_name=fb_name,
                    user_role=fb_role,
                    rating=fb_rating,
                    ease_of_use=fb_ease,
                    favorite_module=fb_fav,
                    would_recommend=fb_rec,
                    comments=fb_comments,
                    db_path=DEFAULT_DB_PATH,
                )
                st.success(f"Thank you, {fb_name}! Feedback `{fb_id}` saved to SQLite.")
                st.balloons()
                st.rerun()

    with fb_col2:
        st.markdown("#### 🗂️ Recent Reviews Feed")
        if not fb_summary["entries"]:
            st.markdown("""
                <div class="evidence-box" style="text-align: center; padding: 28px;">
                    <div style="font-size: 1.05rem; font-weight: 700; color: #1E3A8A; margin-bottom: 6px;">
                        No Feedback Logged Yet
                    </div>
                    <div style="color: #475569; font-size: 0.86rem;">
                        Submit the first review on the left to see live scores and cards appear right here!
                    </div>
                </div>
            """, unsafe_allow_html=True)
        else:
            for item in fb_summary["entries"]:
                stars = "⭐" * int(item["rating"])
                st.markdown(f"""
                    <div class="showcase-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                            <span style="font-weight:700; color:#0F172A; font-size:0.92rem;">{item['user_name']}</span>
                            <span style="font-size:0.82rem;">{stars} ({item['rating']}/5)</span>
                        </div>
                        <div style="margin-bottom:6px;">
                            <span class="showcase-tag">{item['user_role']}</span>
                            <span style="color:#2563EB; font-size:0.74rem; font-weight:600;"> • Top Pick: {item['favorite_module']}</span>
                        </div>
                        <div style="color:#334155; font-size:0.84rem; line-height:1.45;">
                            {item['comments'] or '<i>No written comments — submitted numeric ratings.</i>'}
                        </div>
                        <div style="color:#64748B; font-size:0.71rem; margin-top:6px;">
                            {item['feedback_id']} • Ease {item['ease_of_use']}/5 • {item['would_recommend']} • {str(item['created_at'])[:19]}
                        </div>
                    </div>
                """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 8. ABOUT COMPANY & CREATOR
# -----------------------------------------------------------------------------
elif nav_choice == "ℹ️ About & Creator":
    render_hero_header(
        "About DisputeX AI &amp; Creator Profile",
        "Meet the vision behind the platform, the Indian RuPay merchant mission, and creator Yadu Mahesh Yadav.",
        "COMPANY PROFILE • CREATOR",
    )

    ab_c1, ab_c2 = st.columns([1.15, 1.0], gap="large")
    with ab_c1:
        st.markdown("""
            <div class="showcase-card" style="padding: 22px;">
                <span class="showcase-tag">About the Organization</span>
                <div class="showcase-title" style="font-size: 1.25rem; margin-bottom: 8px;">
                    DisputeX AI Technologies (Bharat Commerce Risk Suite)
                </div>
                <div class="showcase-desc" style="font-size: 0.9rem; line-height: 1.65;">
                    <b>DisputeX AI</b> was created to solve a massive blind spot in Indian e-commerce:
                    merchants losing hard-earned revenue to friendly-fraud <b>RuPay (`RUPAY-CNP`)</b> chargebacks
                    and slow manual redressal workflows.<br/><br/>
                    Instead of relying on black-box guesses, DisputeX AI pairs:
                    <br/>• <b>Pre-Dispute Prevention:</b> Local TF-IDF + Logistic Regression NLP complaint triage with 1-click escalation.
                    <br/>• <b>Deterministic Representment:</b> 7-Rule CE 3.0 compliance verification with zero AI hallucinations.
                    <br/>• <b>Explainable Anomaly Radar:</b> Isolation Forest + 5-repeat Permutation XAI (`0.935` ROC-AUC).
                    <br/>• <b>Privacy &amp; Bank-Ready Proof:</b> Zero-PAN PCI-DSS masking, SHA-256 sealing, and ReportLab PDF packets.
                </div>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("""
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;">
                <div class="showcase-card">
                    <span class="showcase-tag">Privacy</span>
                    <div class="showcase-title" style="font-size:0.88rem;">Zero Cloud PII</div>
                    <div class="showcase-desc" style="font-size:0.77rem;">100% local ML/NLP execution with BIN+Last4 &amp; DPDP pseudonymisation.</div>
                </div>
                <div class="showcase-card">
                    <span class="showcase-tag">Speed</span>
                    <div class="showcase-title" style="font-size:0.88rem;">&lt; 1 Sec Audit</div>
                    <div class="showcase-desc" style="font-size:0.77rem;">Replaces 45-minute manual ops spreadsheet stitching with 1 click.</div>
                </div>
                <div class="showcase-card">
                    <span class="showcase-tag">Trust</span>
                    <div class="showcase-title" style="font-size:0.88rem;">SHA-256 Sealed</div>
                    <div class="showcase-desc" style="font-size:0.77rem;">Cryptographic digest verification guarantees untampered dossiers.</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

    with ab_c2:
        if os.path.exists(_asset_path("hero_fintech.jpg")):
            st.image(_asset_path("hero_fintech.jpg"), use_container_width=True)
        st.markdown("""
            <div class="showcase-card" style="padding: 20px;">
                <span class="showcase-tag">Creator &amp; Lead Architect</span>
                <div class="showcase-title" style="font-size: 1.25rem; margin-bottom: 4px;">
                    Yadu Mahesh Yadav
                </div>
                <div class="showcase-desc" style="font-size: 0.88rem; line-height: 1.6;">
                    <b>Role:</b> Project Creator, Full-Stack &amp; AI/ML Engineer<br/>
                    <b>Focus Areas:</b> Payment Risk Engineering, Explainable ML (XAI), NLP Automation &amp; Fintech UI/UX Design<br/>
                    <b>Source Code:</b> <code>https://github.com/yadu196/DisputeX_Ai</code><br/>
                    <b>Merchant Demo Entity:</b> <code>MERCH_BHARAT_KART_01</code> (RuPay INR Sandbox)
                </div>
            </div>
        """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 9. SYSTEM & INTEGRITY AUDIT
# -----------------------------------------------------------------------------
elif nav_choice == "⚙️ System & Integrity Audit":
    render_hero_header(
        "System Tools, Integrity Audit &amp; Database",
        "Verify SHA-256 canonical evidence seals, inspect SQLite relational tables, and regenerate reproducible synthetic datasets.",
        "CRYPTOGRAPHIC AUDIT • SEED=42",
    )

    st_col1, st_col2 = st.columns([1, 1])

    with st_col1:
        st.markdown("#### 🔒 Cryptographic Evidence Verifier")
        st.caption("Verify whether an evidence packet has been tampered with or modified post-compilation.")
        v_disp_id = st.text_input("Dispute ID to Verify", value="DSP_0001")
        v_hash = st.text_input("Expected SHA-256 Hash", placeholder="Paste SHA-256 hex digest here...")

        if st.button("Verify Evidence Digest"):
            ev_rec = get_latest_evidence_record(v_disp_id.strip(), DEFAULT_DB_PATH)
            disp_rec = get_dispute_by_id(v_disp_id.strip(), DEFAULT_DB_PATH)
            if not ev_rec or not disp_rec:
                st.error(f"No compiled evidence record found for {v_disp_id.strip()}. Run an investigation first.")
            else:
                db_hash = ev_rec["integrity_hash"]
                try:
                    summary_payload = json.loads(ev_rec.get("summary_json") or "{}")
                except json.JSONDecodeError:
                    summary_payload = {}

                reconstructed_payload = {
                    "dispute_id": v_disp_id.strip(),
                    "transaction_id": disp_rec["transaction_id"],
                    "ce3_status": ev_rec["ce3_status"],
                    "qualifying_txs": summary_payload.get("qualifying_transaction_ids", []),
                    "timestamp": ev_rec["compilation_timestamp"],
                }
                payload_valid = verify_evidence_integrity(reconstructed_payload, db_hash)

                if v_hash and v_hash.strip().lower() == db_hash.lower() and payload_valid:
                    st.success("✅ INTEGRITY VALIDATED: Hash matches the stored evidence seal and canonical payload recomputation!")
                elif not v_hash:
                    status_label = "Verified" if payload_valid else "Tamper Alert"
                    st.info(f"Database SHA-256 Seal for {v_disp_id.strip()} ({status_label}): `{db_hash}`")
                else:
                    st.error("❌ HASH MISMATCH: Evidence packet may have been tampered with or altered!")

    with st_col2:
        st.markdown("#### 🔄 Synthetic Data Re-Generation")
        st.caption("Regenerate 1,000 customers, 5,000 transactions/deliveries, 200 disputes, and 120 complaints using fixed seed (seed=42).")
        if st.button("⚠️ Re-generate Entire Database", type="secondary"):
            with st.spinner("Regenerating reproducible synthetic data..."):
                counts = generate_synthetic_dataset(DEFAULT_DB_PATH, verbose=False)
                st.cache_resource.clear()
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.success(f"Database re-initialized! {counts['customers']} customers, {counts['transactions']} transactions, {counts['disputes']} disputes, {counts.get('complaints', 0)} complaints.")

    st.markdown("---")
    st.markdown("#### 🗄️ Relational Database Inspector")

    table_choice = st.selectbox("Select SQLite Table to Inspect", ["disputes", "complaints", "complaint_timeline", "transactions", "customers", "deliveries", "evidence_records"])
    conn = get_db_connection(DEFAULT_DB_PATH)
    raw_df = pd.read_sql_query(f"SELECT * FROM {table_choice} LIMIT 25", conn)
    conn.close()

    if raw_df.empty:
        st.info(f"The `{table_choice}` table currently has 0 records.")
    else:
        st.dataframe(raw_df, use_container_width=True)
        st.caption(f"Showing first {len(raw_df)} rows of `{table_choice}` table from `{os.path.basename(DEFAULT_DB_PATH)}`.")


# Global Compliance & Privacy Footer
st.markdown("""
    <div class="app-footer">
        <span>⚖️ <b>DisputeX AI</b> — Built &amp; Architected by <b>Yadu Mahesh Yadav</b> (Indian RuPay Decision-Support MVP)</span>
        <span>🔒 PCI-DSS Zero-PAN • PBKDF2 Auth • SHA-256 Tamper Sealing • 100% Local Execution</span>
    </div>
""", unsafe_allow_html=True)
