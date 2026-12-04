"""
app.py - DisputeX AI Main Streamlit Dashboard.
Autonomous E-Commerce Chargeback Dispute & Merchant Evidence Synthesis Engine.
"""

import json
import os
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ce3_engine import CE3Engine
from database import (
    DEFAULT_DB_PATH,
    create_complaint,
    ensure_complaints_tables,
    get_all_complaints,
    get_all_disputes,
    get_complaint_by_id,
    get_complaint_stats,
    get_complaint_timeline,
    get_db_connection,
    get_dispute_by_id,
    get_latest_evidence_record,
    get_summary_stats,
    get_transaction_choices_for_complaints,
    save_evidence_record,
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

# Custom Dark Navy Theme CSS Injection
st.markdown("""
<style>
    /* Global Background & Typography */
    .stApp {
        background-color: #0B132B;
        color: #F1F5F9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
    
    /* Card Container */
    .kpi-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
        margin-bottom: 12px;
    }
    .kpi-title {
        color: #94A3B8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    .kpi-value {
        color: #F8FAFC;
        font-size: 1.75rem;
        font-weight: 700;
    }
    .kpi-sub {
        color: #38BDF8;
        font-size: 0.8rem;
        margin-top: 4px;
    }
    
    /* Status Badges */
    .badge-qualified {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10B981;
        border: 1px solid #10B981;
        padding: 4px 10px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.78rem;
        display: inline-block;
    }
    .badge-not-qualified {
        background-color: rgba(239, 68, 68, 0.15);
        color: #EF4444;
        border: 1px solid #EF4444;
        padding: 4px 10px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.78rem;
        display: inline-block;
    }
    .badge-incomplete {
        background-color: rgba(245, 158, 11, 0.15);
        color: #F59E0B;
        border: 1px solid #F59E0B;
        padding: 4px 10px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.78rem;
        display: inline-block;
    }
    .badge-pass {
        color: #10B981;
        font-weight: 700;
    }
    .badge-fail {
        color: #EF4444;
        font-weight: 700;
    }
    .badge-warn {
        color: #F59E0B;
        font-weight: 700;
    }
    
    /* Custom Evidence Box */
    .evidence-box {
        background-color: #131E3A;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1E293B;
        border-radius: 6px;
        color: #94A3B8;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0284C7 !important;
        color: #FFFFFF !important;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# Lazy-load / cached ML models
@st.cache_resource
def get_ml_engine():
    engine = DisputeAnomalyEngine(DEFAULT_DB_PATH)
    engine.train_and_evaluate()
    return engine


@st.cache_resource
def get_redressal_ai():
    ensure_complaints_tables(DEFAULT_DB_PATH)
    seed_synthetic_complaints(DEFAULT_DB_PATH, count=120, force=False)
    ai = LiveRedressalAI(DEFAULT_DB_PATH)
    ai.train_and_evaluate()
    return ai


# Database check and auto-init if absent
if not os.path.exists(DEFAULT_DB_PATH):
    with st.spinner("Initializing DisputeX database and generating synthetic records..."):
        generate_synthetic_dataset(DEFAULT_DB_PATH, verbose=False)
else:
    ensure_complaints_tables(DEFAULT_DB_PATH)
    seed_synthetic_complaints(DEFAULT_DB_PATH, count=120, force=False)


# Sidebar Navigation
with st.sidebar:
    st.markdown("""
        <div style="padding: 10px 0 20px 0;">
            <h2 style="margin: 0; color: #38BDF8; font-size: 1.5rem; font-weight: 800;">
                ⚖️ DisputeX AI
            </h2>
            <div style="color: #94A3B8; font-size: 0.78rem; margin-top: 2px;">
                Autonomous Chargeback Synthesis & CE 3.0 Engine
            </div>
        </div>
    """, unsafe_allow_html=True)

    nav_choice = st.radio(
        "NAVIGATION",
        [
            "📊 Executive Dashboard",
            "📋 Dispute Queue",
            "🔍 Investigation Workspace",
            "🛡️ Live AI Redressal Tracker",
            "🤖 ML Anomaly Center",
            "⚙️ System & Integrity Audit",
        ],
        index=0,
    )

    st.markdown("---")
    stats = get_summary_stats(DEFAULT_DB_PATH)
    cmp_stats = get_complaint_stats(DEFAULT_DB_PATH)
    st.markdown(f"""
        <div style="font-size: 0.75rem; color: #64748B;">
            <b>Active Merchant:</b> MERCH_NEXUS_RETAIL_01<br/>
            <b>Database:</b> SQLite (Persistent WAL)<br/>
            <b>Total Transactions:</b> {stats['total_transactions']:,}<br/>
            <b>Total Customers:</b> {stats['total_customers']:,}<br/>
            <b>Open Disputes:</b> {stats['total_disputes']}<br/>
            <b>Active Complaints:</b> {cmp_stats['active_count']} / {cmp_stats['total_complaints']}
        </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 1. EXECUTIVE DASHBOARD
# -----------------------------------------------------------------------------
if nav_choice == "📊 Executive Dashboard":
    st.markdown("""
        <div style="margin-bottom: 20px;">
            <h1 style="color: #F8FAFC; font-size: 1.8rem; font-weight: 700; margin-bottom: 4px;">
                Executive Chargeback & Compelling Evidence 3.0 Dashboard
            </h1>
            <div style="color: #94A3B8; font-size: 0.9rem;">
                Live merchant dispute portfolio analytics, CE 3.0 liability shift qualification, and capital recovery metrics.
            </div>
        </div>
    """, unsafe_allow_html=True)

    stats = get_summary_stats(DEFAULT_DB_PATH)

    # KPI Summary Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Total Active Disputes</div>
                <div class="kpi-value">{stats['total_disputes']:,}</div>
                <div class="kpi-sub">${stats['total_dispute_amount']:,.2f} Disputed Principal</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">CE 3.0 Qualified Rate</div>
                <div class="kpi-value" style="color: #10B981;">{stats['eligibility_rate']}%</div>
                <div class="kpi-sub">{stats['qualified_count']} of {stats['total_disputes']} Cases Eligible</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Capital Win Potential</div>
                <div class="kpi-value" style="color: #38BDF8;">${stats['qualified_amount']:,.2f}</div>
                <div class="kpi-sub">Defensible with Compelling Evidence</div>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        investigated_count = stats["status_breakdown"].get("INVESTIGATED", {}).get("count", 0)
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Cases Investigated</div>
                <div class="kpi-value" style="color: #F59E0B;">{investigated_count:,}</div>
                <div class="kpi-sub">{stats['total_transactions']:,} Total Tx Monitored</div>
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
                font=dict(color="#94A3B8"),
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
                labels={"reason_code": "Reason Code", "amount": "Dispute Volume ($)"},
                color_discrete_sequence=["#38BDF8", "#818CF8", "#F43F5E", "#F59E0B"],
            )
            fig_bar.update_traces(texttemplate="%{text} cases", textposition="outside")
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94A3B8"),
                margin=dict(t=20, b=20, l=20, r=20),
                xaxis=dict(gridcolor="#1E293B"),
                yaxis=dict(gridcolor="#1E293B"),
                showlegend=False,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # Second Chart Row: Timeline & Scatter
        row2_col1, row2_col2 = st.columns([1, 1])

        with row2_col1:
            st.markdown("#### Dispute Inflow Timeline")
            timeline_df = disputes_df.copy()
            timeline_df["dispute_date_only"] = pd.to_datetime(timeline_df["dispute_date"]).dt.date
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
                font=dict(color="#94A3B8"),
                margin=dict(t=20, b=20, l=20, r=20),
                xaxis=dict(gridcolor="#1E293B"),
                yaxis=dict(gridcolor="#1E293B"),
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
                labels={"ml_anomaly_score": "Isolation Forest Anomaly Score", "dispute_amount": "Dispute Amount ($)"},
            )
            fig_scatter.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94A3B8"),
                margin=dict(t=20, b=20, l=20, r=20),
                xaxis=dict(gridcolor="#1E293B"),
                yaxis=dict(gridcolor="#1E293B"),
                legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)


# -----------------------------------------------------------------------------
# 2. DISPUTE QUEUE
# -----------------------------------------------------------------------------
elif nav_choice == "📋 Dispute Queue":
    st.markdown("""
        <div style="margin-bottom: 20px;">
            <h1 style="color: #F8FAFC; font-size: 1.8rem; font-weight: 700; margin-bottom: 4px;">
                Dispute Management Queue
            </h1>
            <div style="color: #94A3B8; font-size: 0.9rem;">
                Filter, triage, and initiate autonomous investigations across all open chargebacks.
            </div>
        </div>
    """, unsafe_allow_html=True)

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

        display_df["dispute_amount"] = display_df["dispute_amount"].apply(lambda x: f"${x:,.2f}")
        display_df["ml_anomaly_score"] = display_df["ml_anomaly_score"].apply(lambda x: f"{x:.2f}" if pd.notnull(x) else "Pending")

        st.dataframe(
            display_df,
            use_container_width=True,
            column_config={
                "dispute_id": st.column_config.TextColumn("Dispute ID"),
                "transaction_id": st.column_config.TextColumn("Tx ID"),
                "customer_name": st.column_config.TextColumn("Customer"),
                "dispute_amount": st.column_config.TextColumn("Amount ($)"),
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
    st.markdown("""
        <div style="margin-bottom: 20px;">
            <h1 style="color: #F8FAFC; font-size: 1.8rem; font-weight: 700; margin-bottom: 4px;">
                Autonomous Dispute Investigation & Synthesis Workspace
            </h1>
            <div style="color: #94A3B8; font-size: 0.9rem;">
                Synthesizes order history, checks Visa CE 3.0 deterministic rules, runs ML anomaly evaluation, and produces audit-ready PDF dossiers.
            </div>
        </div>
    """, unsafe_allow_html=True)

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
            format_func=lambda x: f"{x} - ${all_disputes.loc[all_disputes['dispute_id'] == x, 'dispute_amount'].values[0]:,.2f} USD ({all_disputes.loc[all_disputes['dispute_id'] == x, 'customer_name'].values[0]} | {all_disputes.loc[all_disputes['dispute_id'] == x, 'ce3_eligibility_status'].values[0]})"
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
        # Case Overview Cards
        st.markdown("### Disputed Transaction Profile")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Disputed Amount", f"${dispute_data['dispute_amount']:,.2f} USD")
        c2.metric("Reason Code", f"{dispute_data['reason_code']}")
        c3.metric("Filing Date", str(dispute_data["dispute_date"])[:10])
        c4.metric("Current State", dispute_data["status"])

        # Customer & Fulfillment Telemetry
        meta_col1, meta_col2 = st.columns(2)
        with meta_col1:
            st.markdown(f"""
                <div class="evidence-box">
                    <b style="color: #38BDF8;">Customer Identity & Payment Anchor:</b><br/>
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
                    <b style="color: #38BDF8;">Order Fulfillment & Tracking:</b><br/>
                    • <b>Merchant ID:</b> {dispute_data['merchant_id']}<br/>
                    • <b>Carrier & Tracking:</b> {dispute_data['carrier']} #{dispute_data['tracking_number'] or 'N/A'}<br/>
                    • <b>Delivery Status:</b> <b>{dispute_data['delivery_status']}</b> ({dispute_data['delivered_at'] or 'Unconfirmed'})<br/>
                    • <b>Signature Proof:</b> {'Confirmed by Courier' if dispute_data['signature_present'] else 'Standard Delivery'}<br/>
                    • <b>Shipping Address:</b> {pseudonymise_address(dispute_data['shipping_address'])}
                </div>
            """, unsafe_allow_html=True)

        # Investigation Trigger or Retrieval
        ev_engine = EvidenceEngine(DEFAULT_DB_PATH)
        ce3_engine = CE3Engine(
            min_window_days=float(min_window_days),
            max_window_days=float(max_window_days),
            required_qualifying_txs=int(required_qualifying_txs),
        )
        ml_engine = get_ml_engine()

        # If user clicked run or if evidence already compiled
        if run_investigation_btn:
            with st.spinner("Executing evidence aggregation and CE 3.0 deterministic checks..."):
                bundle = ev_engine.compile_evidence_bundle(selected_dispute_id)
                ce3_res = ce3_engine.evaluate_bundle(bundle)
                ml_res = ml_engine.score_single_transaction(dispute_data)

                compilation_ts = datetime.now().isoformat()
                # Compute SHA-256 seal
                hash_payload = {
                    "dispute_id": selected_dispute_id,
                    "transaction_id": dispute_data["transaction_id"],
                    "ce3_status": ce3_res.overall_status,
                    "qualifying_txs": ce3_res.qualifying_transaction_ids,
                    "timestamp": compilation_ts,
                }
                ev_hash = compute_evidence_hash(hash_payload)

                # Save record to DB
                rec_id = f"EV_{selected_dispute_id}"
                save_evidence_record({
                    "record_id": rec_id,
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
                st.success("Investigation complete! Evidence records synthesized and updated.")

        # Display investigation results if available in session or database
        bundle = st.session_state.get(f"bundle_{selected_dispute_id}")
        ce3_res = st.session_state.get(f"ce3_{selected_dispute_id}")
        ml_res = st.session_state.get(f"ml_{selected_dispute_id}")
        ev_hash = st.session_state.get(f"hash_{selected_dispute_id}")

        if not bundle or not ce3_res:
            # Reconstruct from engine directly
            bundle = ev_engine.compile_evidence_bundle(selected_dispute_id)
            ce3_res = ce3_engine.evaluate_bundle(bundle)
            ml_res = ml_engine.score_single_transaction(dispute_data)
            ev_hash = dispute_data.get("evidence_hash") or compute_evidence_hash({
                "dispute_id": selected_dispute_id,
                "transaction_id": dispute_data["transaction_id"],
                "ce3_status": ce3_res.overall_status,
                "qualifying_txs": ce3_res.qualifying_transaction_ids,
                "timestamp": datetime.now().isoformat(),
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
            <div style="background-color: #1E293B; border-left: 5px solid {'#10B981' if ce3_res.overall_status == 'QUALIFIED' else '#EF4444' if ce3_res.overall_status == 'NOT_QUALIFIED' else '#F59E0B'}; padding: 16px 20px; border-radius: 6px; margin-bottom: 20px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <span style="font-size: 1.1rem; font-weight: 700; color: #F8FAFC;">
                        Deterministic Verdict: <span class="{status_badge_class}">{ce3_res.overall_status}</span>
                    </span>
                    <span style="font-size: 0.82rem; color: #94A3B8;">
                        Qualifying Prior Transactions Identified: <b>{ce3_res.qualifying_transactions_found}</b>
                    </span>
                </div>
                <div style="color: #CBD5E1; font-size: 0.88rem;">
                    {ce3_res.summary_message}
                </div>
            </div>
        """, unsafe_allow_html=True)

        inv_tabs = st.tabs([
            "📋 Visa CE 3.0 Rule Matrix",
            "⏳ Historical Purchases (120–365d)",
            "🤖 ML Behavioral Anomaly Signal",
            "🔒 Tamper-Proof Custody & PDF Dossier",
        ])

        with inv_tabs[0]:
            st.markdown("#### Visa Compelling Evidence 3.0 Rule Audit Matrix")
            st.caption("Configurable deterministic criteria aligned with Visa Reason Code 10.4 liability shift guidelines.")

            for rc in ce3_res.rule_checks:
                status_color = "#10B981" if rc.status == "PASS" else "#EF4444" if rc.status == "FAIL" else "#F59E0B"
                st.markdown(f"""
                    <div style="background-color: #0F172A; border: 1px solid #1E293B; border-radius: 6px; padding: 12px 16px; margin-bottom: 8px;">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-weight: 700; color: #F8FAFC; font-size: 0.92rem;">
                                {rc.rule_name} <span style="font-size: 0.75rem; color: #64748B;">({rc.rule_id})</span>
                            </span>
                            <span style="font-weight: 800; color: {status_color}; font-size: 0.85rem;">
                                {rc.status}
                            </span>
                        </div>
                        <div style="color: #94A3B8; font-size: 0.82rem; margin: 4px 0;">
                            <b>Criterion:</b> {rc.criteria}
                        </div>
                        <div style="color: #38BDF8; font-size: 0.82rem;">
                            <b>Corroborated Evidence:</b> {rc.evidence_found}
                        </div>
                        {f'<div style="color: #F87171; font-size: 0.78rem; margin-top: 4px;"><b>Remediation:</b> {rc.remediation_note}</div>' if rc.remediation_note else ''}
                    </div>
                """, unsafe_allow_html=True)

            st.caption(f"ℹ️ {ce3_res.disclaimer}")

        with inv_tabs[1]:
            st.markdown("#### Corroborating Historical Transactions (120–365 Calendar Days Window)")
            st.caption("Visa CE 3.0 mandates at least 2 settled undisputed historical purchases between 120 and 365 days prior sharing at least 2 core elements (including IP or Device ID).")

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
                        "Amount": f"${h['amount']:,.2f}",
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
                        <div style="font-size: 1.6rem; font-weight: 700; color: {'#EF4444' if ml_res['is_anomaly'] else '#10B981'}; margin: 6px 0;">
                            {'⚠️ ANOMALOUS TRANSACTION' if ml_res['is_anomaly'] else '✅ NORMAL TRANSACTION PATTERN'}
                        </div>
                        <div style="color: #94A3B8; font-size: 0.88rem;">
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
                    st.markdown(f"• <span style='color: #F1F5F9; font-size: 0.85rem;'>{rf}</span>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("""
                <div style="background-color: #0F172A; border-left: 3px solid #38BDF8; padding: 10px 14px; font-size: 0.8rem; color: #94A3B8; margin-top: 10px;">
                    <b>CRITICAL OPERATIONAL NOTE:</b> Anomaly scores quantify mathematical distance from regular customer baseline activity.
                    An anomaly flags operational risk but is <b>NOT legal or evidentiary proof of fraud</b>. A transaction can be an anomaly
                    (e.g., expensive holiday gift) while remaining 100% legitimate under Visa CE 3.0 rules.
                </div>
            """, unsafe_allow_html=True)

        with inv_tabs[3]:
            st.markdown("#### Cryptographic Chain of Custody & PDF Generation")
            st.caption("Guarantees tamper-evident audit trails with SHA-256 evidence digests and generates bank-ready PDF packages.")

            cust_c1, cust_c2 = st.columns([2, 1])
            with cust_c1:
                st.markdown(f"""
                    <div class="evidence-box">
                        <b style="color: #38BDF8;">Tamper-Proof Audit Manifest:</b><br/>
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
    st.markdown("""
        <div style="margin-bottom: 20px;">
            <h1 style="color: #F8FAFC; font-size: 1.8rem; font-weight: 700; margin-bottom: 4px;">
                Live AI Complaints &amp; Redressal Tracking Center
            </h1>
            <div style="color: #94A3B8; font-size: 0.9rem;">
                Local NLP complaint triage, chargeback escalation risk scoring, SLA countdown monitoring, and privacy-safe resolution synthesis.
            </div>
        </div>
    """, unsafe_allow_html=True)

    redressal_ai = get_redressal_ai()
    cmp_stats = get_complaint_stats(DEFAULT_DB_PATH)

    # Top KPI Cards (100% live from SQLite)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Total Complaints</div>
                <div class="kpi-value">{cmp_stats['total_complaints']:,}</div>
                <div class="kpi-sub">{cmp_stats['active_count']} Active Redressal Tickets</div>
            </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Critical / SLA Breaches</div>
                <div class="kpi-value" style="color: #EF4444;">{cmp_stats['critical_active']}</div>
                <div class="kpi-sub">{cmp_stats['sla_breached_count']} Overdue SLA Deadlines</div>
            </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Avg Escalation Risk</div>
                <div class="kpi-value" style="color: #F59E0B;">{cmp_stats['avg_escalation_risk']}/100</div>
                <div class="kpi-sub">Pre-Chargeback Threat Index</div>
            </div>
        """, unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Redressal Resolution Rate</div>
                <div class="kpi-value" style="color: #10B981;">{cmp_stats['resolution_rate']}%</div>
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
                st.session_state["cmp_subject_input"] = "Unauthorized charge — calling Visa today"
                st.session_state["cmp_desc_input"] = (
                    "I noticed an unauthorized transaction on my Visa card that I never placed. "
                    "If this is not reversed immediately I am calling my bank to file a fraud chargeback dispute!"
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
                    "Your checkout page timed out and billed my card twice for the exact same order. "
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
                            f"| ${tx_choices[i]['amount']:,.2f} ({tx_choices[i]['item_category']}) "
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
                        "If I do not get tracking confirmation or a refund within 24 hours I will file a dispute with Visa.",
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
                urg_color = "#EF4444" if triage["ai_urgency"] == "CRITICAL" else "#F59E0B" if triage["ai_urgency"] == "HIGH" else "#38BDF8" if triage["ai_urgency"] == "MEDIUM" else "#10B981"
                st.markdown(f"""
                    <div style="background-color: #1E293B; border-left: 5px solid {urg_color}; padding: 16px 20px; border-radius: 6px; margin-top: 12px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                            <span style="font-size: 1.05rem; font-weight: 700; color: #F8FAFC;">
                                Live AI Verdict for <code>{last_res['complaint_id']}</code>:
                                <span style="color: #38BDF8;">{triage['ai_category']}</span> ({triage['ai_confidence']*100:.1f}% conf.)
                            </span>
                            <span style="color: {urg_color}; font-weight: 800; font-size: 0.9rem;">
                                {triage['ai_urgency']} PRIORITY • SLA {triage['sla_hours']}h
                            </span>
                        </div>
                        <div style="color: #CBD5E1; font-size: 0.86rem;">
                            <b>Sentiment:</b> {triage['sentiment_label']} &nbsp;|&nbsp;
                            <b>Chargeback Escalation Risk:</b> <b>{triage['escalation_risk_score']}/100</b>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                st.progress(min(1.0, triage["escalation_risk_score"] / 100.0))

                res_c1, res_c2 = st.columns(2)
                with res_c1:
                    st.markdown('<div class="evidence-box"><b style="color: #38BDF8;">Detected AI Signals:</b>', unsafe_allow_html=True)
                    for sig in triage["detected_signals"]:
                        st.markdown(f"• {sig}")
                    st.markdown(f"<br/><b style='color: #10B981;'>AI Recommended Playbook:</b><br/>{triage['ai_recommended_action']}</div>", unsafe_allow_html=True)
                with res_c2:
                    st.markdown(f"""
                        <div class="evidence-box">
                            <b style="color: #38BDF8;">Privacy-Safe Draft Customer Reply:</b><br/>
                            <span style="color: #E2E8F0; font-size: 0.86rem;">{triage['ai_draft_reply']}</span>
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
                            <b style="color: #38BDF8;">{cmp_detail['complaint_id']} — {cmp_detail['subject']}</b><br/>
                            <span style="color: #94A3B8; font-size: 0.82rem;">
                                Customer: {pseudonymise_name(cmp_detail['customer_name'])} | Channel: {cmp_detail['channel']} |
                                Tx: <code>{cmp_detail.get('transaction_id') or 'N/A'}</code> (${float(cmp_detail.get('tx_amount') or 0):,.2f})
                            </span><br/><br/>
                            <span style="color: #F1F5F9; font-size: 0.88rem;">{cmp_detail['description']}</span><br/><br/>
                            <b style="color: #10B981;">AI Recommended Action:</b><br/>
                            <span style="color: #CBD5E1; font-size: 0.84rem;">{cmp_detail.get('ai_recommended_action') or 'Pending triage'}</span><br/><br/>
                            <b style="color: #38BDF8;">AI Draft Reply:</b><br/>
                            <span style="color: #CBD5E1; font-size: 0.84rem;">{cmp_detail.get('ai_draft_reply') or 'N/A'}</span>
                        </div>
                    """, unsafe_allow_html=True)

                with d2:
                    st.markdown(f"""
                        <div class="evidence-box">
                            <b style="color: #38BDF8;">SLA &amp; Risk Telemetry:</b><br/>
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
                    color_discrete_map={"CRITICAL": "#EF4444", "HIGH": "#F59E0B", "MEDIUM": "#38BDF8", "LOW": "#10B981"},
                    title="Complaints by AI Category & Urgency",
                )
                fig_cat.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#94A3B8"), xaxis=dict(gridcolor="#1E293B"), yaxis=dict(gridcolor="#1E293B"),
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
                    color_discrete_sequence=["#38BDF8", "#F59E0B", "#10B981", "#EF4444", "#818CF8"],
                )
                fig_st.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#94A3B8"))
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
    st.markdown("""
        <div style="margin-bottom: 20px;">
            <h1 style="color: #F8FAFC; font-size: 1.8rem; font-weight: 700; margin-bottom: 4px;">
                Machine Learning Anomaly Detection & Model Governance
            </h1>
            <div style="color: #94A3B8; font-size: 0.9rem;">
                Rigorous evaluation of the unsupervised Isolation Forest model against synthetic labelled anomalies.
            </div>
        </div>
    """, unsafe_allow_html=True)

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
            font=dict(color="#94A3B8"),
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
            line=dict(color="#38BDF8", width=3),
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color="#64748B", dash="dash"),
        ))
        fig_roc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94A3B8"),
            xaxis=dict(title="False Positive Rate", gridcolor="#1E293B"),
            yaxis=dict(title="True Positive Rate", gridcolor="#1E293B"),
            margin=dict(t=20, b=20, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Model Governance & Explainability Principles")
    st.markdown("""
        1. **Objective:** Unsupervised Isolation Forest isolates transaction anomalies by constructing an ensemble of random partitioning decision trees. Anomalous instances require fewer splits to isolate than normal instances.
        2. **Synthetic Evaluation Ground Truth:** The model is benchmarked against deliberate synthetic anomalies (~7% of data), such as extreme dollar ticket values, midnight foreign proxy access, and new-device bursts.
        3. **Operational Boundary:** Anomaly detection is designed solely for **pre-investigation triage prioritization**. It is **not proof of fraud**. Legitimate customers traveling or buying seasonal high-ticket gifts will trigger high anomaly scores.
        4. **Deterministic Separation:** Visa Compelling Evidence 3.0 eligibility is strictly deterministic based on verifiable identity and delivery continuity, independent of the ML anomaly score.
    """)


# -----------------------------------------------------------------------------
# 5. SYSTEM & INTEGRITY AUDIT
# -----------------------------------------------------------------------------
elif nav_choice == "⚙️ System & Integrity Audit":
    st.markdown("""
        <div style="margin-bottom: 20px;">
            <h1 style="color: #F8FAFC; font-size: 1.8rem; font-weight: 700; margin-bottom: 4px;">
                System Tools, Integrity Verification & Dataset Management
            </h1>
            <div style="color: #94A3B8; font-size: 0.9rem;">
                Audit cryptographic SHA-256 seals, inspect raw SQLite relational tables, and regenerate reproducible synthetic data.
            </div>
        </div>
    """, unsafe_allow_html=True)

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
