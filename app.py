"""CreditPulse India — Retail Credit Early Warning & Portfolio Stress Monitor.

Covers three separate loan segments — Personal Loans, Vehicle Loans, and Home Loans —
plus a consolidated bank-wide executive view.
"""

from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import json
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    LATEST_SNAPSHOT_MONTH,
    MODELS_DIR,
    RISK_BAND_THRESHOLDS,
    SEGMENTS,
    TEST_END_MONTH,
    TEST_START_MONTH,
    TRAIN_END_MONTH,
)
from src.stress_test import apply_stress_scenario
from src.ui_helpers import (
    CUSTOM_CSS,
    clean_bar_chart,
    clean_line_chart,
    format_inr_crore,
    format_inr_exact,
    format_inr_lakh,
    kpi_card_html,
    risk_badge_html,
    risk_heatmap_chart,
)

APP_NAME = "CreditPulse India"
APP_SUBTITLE = "Retail Credit Early Warning & Portfolio Stress Monitor"

st.set_page_config(
    page_title=f"{APP_NAME} | Retail Credit Early Warning",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data
def load_rbi_context() -> pd.DataFrame:
    return pd.read_csv(DATA_RAW_DIR / "rbi_macro_context.csv")


@st.cache_data
def load_model_metrics() -> dict:
    with open(MODELS_DIR / "model_metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_segment_panel(segment: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_PROCESSED_DIR / f"{segment}_panel.parquet")


@st.cache_data
def load_segment_latest(segment: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_PROCESSED_DIR / f"{segment}_latest_scored.parquet")


@st.cache_resource
def load_champion_model(segment: str, champion_name: str):
    suffix = "hgb" if champion_name == "HistGradientBoosting" else "logreg"
    return joblib.load(MODELS_DIR / f"{segment}_{suffix}.joblib")


def _reband(df: pd.DataFrame, high_cut: float, watch_cut: float) -> pd.DataFrame:
    out = df.copy()
    probs = out["risk_score"].to_numpy()
    out["risk_band"] = np.where(
        probs >= high_cut,
        "High",
        np.where(probs >= watch_cut, "Watch", "Low"),
    )
    out["exposure_at_risk_inr"] = out["outstanding_balance_inr"] * out["risk_score"]
    return out


def _apply_common_filters(
    df: pd.DataFrame,
    states_sel: list[str],
    tiers_sel: list[str],
    dpd_stage_sel: str,
) -> pd.DataFrame:
    out = df
    if states_sel:
        out = out[out["state"].isin(states_sel)]
    if tiers_sel:
        out = out[out["branch_tier"].isin(tiers_sel)]
    if dpd_stage_sel == "Pre-Delinquency Only (0-29 DPD)":
        out = out[out["dpd"] < 30]
    elif dpd_stage_sel == "30+ DPD Only":
        out = out[out["dpd"] >= 30]
    return out


def _recent_dpd_spark(panel: pd.DataFrame, loan_ids: list[str]) -> dict[str, str]:
    sub = panel[panel["loan_id"].isin(loan_ids)].sort_values(["loan_id", "month"])
    tail6 = sub.groupby("loan_id").tail(6)
    return (
        tail6.groupby("loan_id")["dpd"]
        .apply(lambda s: " → ".join(str(int(v)) for v in s))
        .to_dict()
    )


def render_bank_overview(
    metrics: dict,
    rbi_ctx: pd.DataFrame,
    states_sel: list[str],
    tiers_sel: list[str],
    dpd_stage_sel: str,
    high_cut: float,
    watch_cut: float,
) -> None:
    st.markdown(
        f'<div class="ews-header">'
        f'<div class="brand-pill">{APP_NAME} · Executive Portfolio View</div>'
        f'<div class="ews-title">{APP_SUBTITLE}</div>'
        f'<div class="ews-subtitle">Cross-segment monitoring across Personal, Vehicle, and Home Loans '
        f'| Snapshot: <b>{LATEST_SNAPSHOT_MONTH}</b> | Cutoffs: High ≥ <b>{high_cut*100:.0f}%</b>, Watch ≥ <b>{watch_cut*100:.0f}%</b></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="disclaimer-box">'
        '<b>Prototype Notice:</b> Account-level portfolios are synthetically generated for analytics demonstration. '
        'Switch to an individual segment in the sidebar for segment-specific risk drivers, actionable review queues, loan-level cure simulations, and stress testing.'
        '</div>',
        unsafe_allow_html=True,
    )

    latest_frames = []
    trend_frames = []
    summary_rows = []

    for seg, cfg in SEGMENTS.items():
        lat = _reband(
            _apply_common_filters(load_segment_latest(seg), states_sel, tiers_sel, dpd_stage_sel),
            high_cut,
            watch_cut,
        )
        pan = load_segment_panel(seg)
        if states_sel:
            pan = pan[pan["state"].isin(states_sel)]
        if tiers_sel:
            pan = pan[pan["branch_tier"].isin(tiers_sel)]

        latest_frames.append(lat)

        active_pan = pan[pan["account_status"] == "Active"]
        m_trend = (
            active_pan.groupby("month", as_index=False)
            .agg(
                dpd30_rate=("dpd", lambda s: round(float((s >= 30).mean() * 100.0), 2)),
                early_slip_rate=("dpd", lambda s: round(float(((s > 0) & (s < 30)).mean() * 100.0), 2)),
                bounce_rate=("bounced_emi_flag", lambda s: round(float(s.mean() * 100.0), 2)),
            )
        )
        m_trend["Segment"] = cfg["label"]
        trend_frames.append(m_trend)

        aum = float(lat["outstanding_balance_inr"].sum())
        overdue_bal = float(lat.loc[lat["dpd"] > 0, "outstanding_balance_inr"].sum())
        flagged_mask = lat["risk_band"].isin(["High", "Watch"])
        flagged_pct = float(flagged_mask.mean() * 100.0) if len(lat) else 0.0
        high_pct = float((lat["risk_band"] == "High").mean() * 100.0) if len(lat) else 0.0
        champ = metrics[seg]["champion_model"]
        champ_key = "hist_gradient_boosting" if champ == "HistGradientBoosting" else "logistic_regression"

        summary_rows.append({
            "Segment": cfg["label"],
            "Collateral": cfg["collateral"],
            "Active Accounts": f"{len(lat):,}",
            "Total Outstanding": format_inr_crore(aum),
            "Overdue Balance (1+ DPD)": format_inr_crore(overdue_bal),
            "Watch + High Share": f"{flagged_pct:.1f}%",
            "High Risk Share": f"{high_pct:.1f}%",
            "Champion Model": champ,
            "Out-of-Time PR-AUC": f"{metrics[seg][champ_key]['pr_auc']:.3f}",
            "Recall @ Top 15%": f"{metrics[seg][champ_key]['recall_at_top15_pct']:.1f}%",
        })

    all_lat = pd.concat(latest_frames, ignore_index=True)
    all_trend = pd.concat(trend_frames, ignore_index=True)

    total_aum = float(all_lat["outstanding_balance_inr"].sum())
    total_overdue = float(all_lat.loc[all_lat["dpd"] > 0, "outstanding_balance_inr"].sum())
    flagged_bal = float(all_lat.loc[all_lat["risk_band"].isin(["High", "Watch"]), "outstanding_balance_inr"].sum())
    flagged_share = float(all_lat["risk_band"].isin(["High", "Watch"]).mean() * 100.0) if len(all_lat) else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_card_html("Total Active AUM", format_inr_crore(total_aum), f"{len(all_lat):,} active loans"), unsafe_allow_html=True)
    c2.markdown(kpi_card_html("Overdue Balance (1+ DPD)", format_inr_crore(total_overdue), f"{(total_overdue / max(total_aum, 1)) * 100:.1f}% of AUM"), unsafe_allow_html=True)
    c3.markdown(kpi_card_html("Early-Warning Flagged", f"{flagged_share:.1f}%", f"{int(all_lat['risk_band'].isin(['High', 'Watch']).sum()):,} High/Watch accounts"), unsafe_allow_html=True)
    c4.markdown(kpi_card_html("Flagged Exposure", format_inr_crore(flagged_bal), f"{(flagged_bal / max(total_aum, 1)) * 100:.1f}% of AUM"), unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-title">Segment Risk Comparison (Independently Modeled Portfolios)</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown('<div class="section-title">Monthly Portfolio Trend by Segment</div>', unsafe_allow_html=True)
        metric_choice = st.radio(
            "Trend Metric",
            ["30+ DPD Rate (%)", "1–29 DPD Early Slip (%)", "EMI Bounce Rate (%)"],
            horizontal=True,
            label_visibility="collapsed",
        )
        col_map = {
            "30+ DPD Rate (%)": "dpd30_rate",
            "1–29 DPD Early Slip (%)": "early_slip_rate",
            "EMI Bounce Rate (%)": "bounce_rate",
        }
        st.altair_chart(
            clean_line_chart(
                all_trend,
                x="month",
                y=col_map[metric_choice],
                color="Segment",
                y_title=metric_choice,
                height=290,
            ),
            use_container_width=True,
        )
    with col_right:
        st.markdown('<div class="section-title">State-Level Flagged Share (%) & Exposure</div>', unsafe_allow_html=True)
        st_agg = (
            all_lat.groupby("state", as_index=False)
            .agg(
                accounts=("loan_id", "count"),
                aum_cr=("outstanding_balance_inr", lambda s: round(float(s.sum() / 1e7), 2)),
                flagged_pct=("risk_band", lambda s: round(float(s.isin(["High", "Watch"]).mean() * 100.0), 1)),
            )
        )
        st.altair_chart(
            clean_bar_chart(
                st_agg,
                x="flagged_pct",
                y="state",
                x_title="Flagged Accounts (%)",
                y_title="",
                color_hex="#0D9488",
                height=320,
                tooltip_cols=["state", "accounts", "aum_cr", "flagged_pct"],
            ),
            use_container_width=True,
        )

    st.markdown('<div class="section-title">RBI Macro Context Reference (Illustrative Sector Benchmarks)</div>', unsafe_allow_html=True)
    st.dataframe(rbi_ctx, use_container_width=True, hide_index=True)


def render_segment_dashboard(
    segment: str,
    metrics: dict,
    rbi_ctx: pd.DataFrame,
    states_sel: list[str],
    tiers_sel: list[str],
    dpd_stage_sel: str,
    high_cut: float,
    watch_cut: float,
) -> None:
    cfg = SEGMENTS[segment]
    seg_metrics = metrics[segment]
    champ_name = seg_metrics["champion_model"]
    champ_model = load_champion_model(segment, champ_name)

    panel_full = load_segment_panel(segment)
    latest_full = _reband(load_segment_latest(segment), high_cut, watch_cut)

    latest = _apply_common_filters(latest_full, states_sel, tiers_sel, dpd_stage_sel)
    panel = panel_full.copy()
    if states_sel:
        panel = panel[panel["state"].isin(states_sel)]
    if tiers_sel:
        panel = panel[panel["branch_tier"].isin(tiers_sel)]

    st.markdown(
        f'<div class="ews-header">'
        f'<div class="brand-pill">{APP_NAME} · {cfg["label"]}</div>'
        f'<div class="ews-title">{cfg["label"]} — Early Warning & Stress Monitor</div>'
        f'<div class="ews-subtitle">{cfg["description"]} | Collateral: <b>{cfg["collateral"]}</b> | '
        f'Champion Model: <b>{champ_name}</b> | Snapshot: <b>{LATEST_SNAPSHOT_MONTH}</b></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    tabs = st.tabs([
        "📊 Portfolio Overview",
        "🗺️ Risk Hotspots",
        "📋 Review Queue",
        "🔍 Loan Detail & Simulator",
        "⚡ Stress Scenario",
        "📘 Methodology & Guardrails",
    ])

    # ---- TAB 1: PORTFOLIO OVERVIEW ----
    with tabs[0]:
        total_aum = float(latest["outstanding_balance_inr"].sum())
        overdue_bal = float(latest.loc[latest["dpd"] > 0, "outstanding_balance_inr"].sum())
        high_watch = latest["risk_band"].isin(["High", "Watch"])
        flagged_pct = float(high_watch.mean() * 100.0) if len(latest) else 0.0
        dpd30_pct = float((latest["dpd"] >= 30).mean() * 100.0) if len(latest) else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(kpi_card_html("Segment Outstanding", format_inr_crore(total_aum), f"{len(latest):,} filtered active loans"), unsafe_allow_html=True)
        c2.markdown(kpi_card_html("Overdue Balance (1+ DPD)", format_inr_crore(overdue_bal), f"{(overdue_bal / max(total_aum, 1)) * 100:.1f}% of AUM"), unsafe_allow_html=True)
        c3.markdown(kpi_card_html("Early-Warning Share", f"{flagged_pct:.1f}%", f"{int((latest['risk_band'] == 'High').sum())} High | {int((latest['risk_band'] == 'Watch').sum())} Watch"), unsafe_allow_html=True)
        c4.markdown(kpi_card_html("Current 30+ DPD Rate", f"{dpd30_pct:.1f}%", f"Avg FOIR: {latest['foir'].mean() * 100:.1f}% | Avg CIBIL: {latest['cibil_score'].mean():.0f}"), unsafe_allow_html=True)

        st.markdown("")
        active_pan = panel[panel["account_status"] == "Active"]
        monthly = (
            active_pan.groupby("month", as_index=False)
            .agg(
                dpd30_pct=("dpd", lambda s: round(float((s >= 30).mean() * 100.0), 2)),
                early_slip_pct=("dpd", lambda s: round(float(((s > 0) & (s < 30)).mean() * 100.0), 2)),
                bounce_pct=("bounced_emi_flag", lambda s: round(float(s.mean() * 100.0), 2)),
                avg_dpd=("dpd", lambda s: round(float(s.mean()), 2)),
            )
        )

        col1, col2 = st.columns([1.35, 1.0])
        with col1:
            st.markdown('<div class="section-title">Monthly Portfolio Health Trajectory</div>', unsafe_allow_html=True)
            ov_view = st.radio(
                "View",
                ["Early Slip (1–29 DPD) vs. 30+ DPD (%)", "EMI Bounce Rate (%)", "Portfolio Avg DPD (Days)"],
                horizontal=True,
                key=f"ov_view_{segment}",
                label_visibility="collapsed",
            )
            if ov_view == "Early Slip (1–29 DPD) vs. 30+ DPD (%)":
                m_melt = monthly.melt(
                    id_vars="month",
                    value_vars=["early_slip_pct", "dpd30_pct"],
                    var_name="Metric",
                    value_name="Rate (%)",
                )
                m_melt["Metric"] = m_melt["Metric"].map({
                    "early_slip_pct": "1-29 DPD (Early Slip)",
                    "dpd30_pct": "30+ DPD (Delinquent)",
                })
                st.altair_chart(
                    clean_line_chart(m_melt, x="month", y="Rate (%)", color="Metric", y_title="Accounts (%)", height=290),
                    use_container_width=True,
                )
            elif ov_view == "EMI Bounce Rate (%)":
                st.altair_chart(
                    clean_line_chart(monthly, x="month", y="bounce_pct", y_title="Bounced EMI (%)", height=290),
                    use_container_width=True,
                )
            else:
                st.altair_chart(
                    clean_line_chart(monthly, x="month", y="avg_dpd", y_title="Average DPD (Days)", height=290),
                    use_container_width=True,
                )

        with col2:
            st.markdown('<div class="section-title">Risk Band Distribution (Current Cutoffs)</div>', unsafe_allow_html=True)
            band_df = (
                latest.groupby("risk_band", as_index=False)
                .agg(
                    accounts=("loan_id", "count"),
                    aum_cr=("outstanding_balance_inr", lambda s: round(float(s.sum() / 1e7), 2)),
                )
            )
            band_chart = (
                alt.Chart(band_df)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("risk_band:N", sort=["High", "Watch", "Low"], title="Risk Band"),
                    y=alt.Y("aum_cr:Q", title="Outstanding AUM (₹ Cr)"),
                    color=alt.Color(
                        "risk_band:N",
                        scale=alt.Scale(domain=["High", "Watch", "Low"], range=["#DC2626", "#D97706", "#16A34A"]),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("risk_band:N", title="Band"),
                        alt.Tooltip("accounts:Q", title="Accounts"),
                        alt.Tooltip("aum_cr:Q", title="AUM (₹ Cr)", format=".2f"),
                    ],
                )
                .properties(height=320)
                .configure_axis(gridColor="#E2E8F0")
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(band_chart, use_container_width=True)

        seg_rbi_idx = {"personal": 0, "vehicle": 1, "home": 2}[segment]
        rbi_row = rbi_ctx.iloc[seg_rbi_idx]
        st.info(
            f"**RBI Macro Context ({rbi_row['rbi_sector_bucket']}):** Illustrative sector GNPA benchmark ~{rbi_row['illustrative_gnpa_pct']}% | "
            f"Credit growth ~{rbi_row['illustrative_credit_growth_yoy_pct']}% YoY. {rbi_row['analytical_note']}"
        )

    # ---- TAB 2: RISK HOTSPOTS ----
    with tabs[1]:
        if latest.empty:
            st.warning("No accounts match the current sidebar filters.")
        else:
            def _agg_hotspot(group_col: str | list[str]) -> pd.DataFrame:
                return (
                    latest.groupby(group_col, as_index=False)
                    .agg(
                        accounts=("loan_id", "count"),
                        aum_cr=("outstanding_balance_inr", lambda s: round(float(s.sum() / 1e7), 2)),
                        flagged_pct=("risk_band", lambda s: round(float(s.isin(["High", "Watch"]).mean() * 100.0), 1)),
                        avg_score_pct=("risk_score_pct", lambda s: round(float(s.mean()), 1)),
                    )
                )

            metric_hs = st.radio(
                "Hotspot Metric",
                ["Flagged Share (%)", "Average Stress Score (%)"],
                horizontal=True,
                key=f"hs_metric_{segment}",
            )
            hs_col = "flagged_pct" if metric_hs == "Flagged Share (%)" else "avg_score_pct"

            st.markdown('<div class="section-title">State × Branch Tier Risk Matrix (Hover for Details)</div>', unsafe_allow_html=True)
            hm_df = _agg_hotspot(["state", "branch_tier"])
            st.altair_chart(risk_heatmap_chart(hm_df, height=300), use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f'<div class="section-title">Top Branches by {metric_hs}</div>', unsafe_allow_html=True)
                br_df = _agg_hotspot("branch").sort_values(hs_col, ascending=False).head(10)
                st.altair_chart(
                    clean_bar_chart(
                        br_df,
                        x=hs_col,
                        y="branch",
                        x_title=metric_hs,
                        color_hex="#DC2626",
                        height=300,
                        tooltip_cols=["branch", "accounts", "aum_cr", "flagged_pct", "avg_score_pct"],
                    ),
                    use_container_width=True,
                )
            with c2:
                seg_dim = {
                    "personal": ("employment_type", "Employment Type"),
                    "vehicle": ("vehicle_category", "Vehicle Category"),
                    "home": ("property_type", "Property Type"),
                }[segment]
                dim_col, dim_title = seg_dim
                st.markdown(f'<div class="section-title">{metric_hs} by {dim_title}</div>', unsafe_allow_html=True)
                st.altair_chart(
                    clean_bar_chart(
                        _agg_hotspot(dim_col),
                        x=dim_col,
                        y=hs_col,
                        x_title=dim_title,
                        y_title=metric_hs,
                        color_hex="#D97706",
                        horizontal=False,
                        height=300,
                        tooltip_cols=[dim_col, "accounts", "aum_cr", "flagged_pct", "avg_score_pct"],
                    ),
                    use_container_width=True,
                )

            c3, c4 = st.columns(2)
            with c3:
                st.markdown(f'<div class="section-title">{metric_hs} by Origination Quarter</div>', unsafe_allow_html=True)
                vq_df = _agg_hotspot("origination_quarter").sort_values("origination_quarter")
                st.altair_chart(
                    clean_bar_chart(
                        vq_df,
                        x="origination_quarter",
                        y=hs_col,
                        x_title="Origination Quarter",
                        y_title=metric_hs,
                        color_hex="#0D9488",
                        horizontal=False,
                        height=280,
                        tooltip_cols=["origination_quarter", "accounts", "aum_cr", "flagged_pct", "avg_score_pct"],
                    ),
                    use_container_width=True,
                )
            with c4:
                st.markdown('<div class="section-title">FOIR Burden Band Summary</div>', unsafe_allow_html=True)
                foir_tmp = latest.copy()
                foir_tmp["foir_band"] = pd.cut(
                    foir_tmp["foir"],
                    bins=[0.0, 0.35, 0.50, 0.65, 1.0],
                    labels=["<= 35% (Low)", "35% - 50% (Moderate)", "50% - 65% (Stretched)", "> 65% (High)"],
                )
                foir_tbl = (
                    foir_tmp.groupby("foir_band", observed=False, as_index=False)
                    .agg(
                        Accounts=("loan_id", "count"),
                        Outstanding=("outstanding_balance_inr", lambda s: format_inr_crore(float(s.sum()))),
                        Flagged=("risk_band", lambda s: f"{s.isin(['High', 'Watch']).mean() * 100:.1f}%" if len(s) else "0.0%"),
                        Avg_Score=("risk_score_pct", lambda s: f"{s.mean():.1f}%" if len(s) else "0.0%"),
                    )
                )
                st.dataframe(foir_tbl, use_container_width=True, hide_index=True)

    # ---- TAB 3: REVIEW QUEUE ----
    with tabs[2]:
        state_key = f"review_status_{segment}"
        if state_key not in st.session_state:
            st.session_state[state_key] = dict(zip(latest_full["loan_id"], latest_full["review_status"]))

        q_base = latest.copy()
        q_base["review_status"] = q_base["loan_id"].map(st.session_state[state_key]).fillna(q_base["review_status"])

        # Live Queue Progress Metrics
        flagged_queue = q_base[q_base["risk_band"].isin(["High", "Watch"])]
        pending_n = int((flagged_queue["review_status"] == "Pending Review").sum())
        contacted_n = int((flagged_queue["review_status"] == "Customer Contacted").sum())
        restructure_n = int((flagged_queue["review_status"] == "Restructure Watch").sum())
        cleared_n = int((flagged_queue["review_status"] == "Cleared").sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Flagged Queue Total", f"{len(flagged_queue):,}")
        m2.metric("Pending Review", f"{pending_n:,}")
        m3.metric("Contacted / Restructure", f"{contacted_n + restructure_n:,}")
        m4.metric("Cleared by Analyst", f"{cleared_n:,}")

        q_c1, q_c2, q_c3, q_c4 = st.columns([1.1, 1.0, 1.0, 1.1])
        band_filter = q_c1.multiselect("Risk Band", ["High", "Watch", "Low"], default=["High", "Watch"], key=f"band_{segment}")
        status_filter = q_c2.multiselect(
            "Review Status",
            ["Pending Review", "Customer Contacted", "Restructure Watch", "Cleared"],
            default=[],
            placeholder="All statuses",
            key=f"st_filt_{segment}",
        )
        driver_kw = q_c3.text_input("Filter ID or Alert Driver", placeholder="e.g. FOIR, EMI, LTV", key=f"search_{segment}")
        sort_by = q_c4.selectbox(
            "Sort Priority By",
            ["Risk Score (Highest)", "Exposure at Risk (₹)", "Outstanding Balance (Highest)"],
            key=f"sort_{segment}",
        )

        q_df = q_base.copy()
        if band_filter:
            q_df = q_df[q_df["risk_band"].isin(band_filter)]
        if status_filter:
            q_df = q_df[q_df["review_status"].isin(status_filter)]
        if driver_kw.strip():
            kw = driver_kw.strip()
            q_df = q_df[
                q_df["loan_id"].str.contains(kw, case=False, na=False)
                | q_df["alert_reasons"].str.contains(kw, case=False, na=False)
                | q_df["branch"].str.contains(kw, case=False, na=False)
            ]

        if sort_by == "Exposure at Risk (₹)":
            q_df = q_df.sort_values(["exposure_at_risk_inr", "risk_score"], ascending=[False, False])
        elif sort_by == "Outstanding Balance (Highest)":
            q_df = q_df.sort_values(["outstanding_balance_inr", "risk_score"], ascending=[False, False])
        else:
            q_df = q_df.sort_values(["risk_score", "outstanding_balance_inr"], ascending=[False, False])

        q_show = q_df.head(60).copy()
        spark_map = _recent_dpd_spark(panel_full, q_show["loan_id"].tolist())
        q_show["Recent 6M DPD"] = q_show["loan_id"].map(spark_map)
        q_show["Outstanding"] = q_show["outstanding_balance_inr"].apply(format_inr_lakh)
        q_show["FOIR %"] = (q_show["foir"] * 100).round(1)

        display_cols = [
            "loan_id",
            "state",
            "branch",
            "risk_band",
            "risk_score_pct",
            "dpd_stage",
            "Outstanding",
            "FOIR %",
            "Recent 6M DPD",
            "alert_reasons",
            "review_status",
        ]
        rename_cols = {
            "loan_id": "Loan ID",
            "state": "State",
            "branch": "Branch",
            "risk_band": "Risk Band",
            "risk_score_pct": "Stress Prob (%)",
            "dpd_stage": "Current Stage",
            "alert_reasons": "Top Alert Drivers",
            "review_status": "Review Status",
        }
        editable_df = q_show[display_cols].rename(columns=rename_cols)

        edited = st.data_editor(
            editable_df,
            use_container_width=True,
            hide_index=True,
            disabled=[c for c in editable_df.columns if c != "Review Status"],
            column_config={
                "Review Status": st.column_config.SelectboxColumn(
                    "Review Status",
                    options=["Pending Review", "Customer Contacted", "Restructure Watch", "Cleared"],
                    required=True,
                ),
                "Stress Prob (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "FOIR %": st.column_config.NumberColumn(format="%.1f%%"),
            },
            key=f"editor_{segment}",
        )

        for _, r in edited.iterrows():
            st.session_state[state_key][r["Loan ID"]] = r["Review Status"]

        dl_c1, dl_c2 = st.columns([1.2, 2.8])
        dl_c1.download_button(
            label="Export Filtered Queue (CSV)",
            data=q_df.drop(columns=["driver_details_json"]).to_csv(index=False).encode("utf-8"),
            file_name=f"creditpulse_{segment}_queue_{LATEST_SNAPSHOT_MONTH}.csv",
            mime="text/csv",
        )
        if not q_show.empty:
            quick_id = dl_c2.selectbox(
                "Quick-Select Account for Loan Detail Tab",
                options=q_show["loan_id"].tolist(),
                key=f"quick_pick_{segment}",
            )
            st.session_state[f"loan_select_{segment}"] = quick_id

    # ---- TAB 4: LOAN DETAIL & SIMULATOR ----
    with tabs[3]:
        if latest.empty:
            st.warning("No accounts available under current filters.")
        else:
            loan_options = latest["loan_id"].tolist()
            default_idx = 0
            saved_pick = st.session_state.get(f"loan_select_{segment}")
            if saved_pick in loan_options:
                default_idx = loan_options.index(saved_pick)

            selected_loan = st.selectbox(
                "Select Loan Account (sorted by highest stress score, or picked from Review Queue)",
                options=loan_options,
                index=default_idx,
                key=f"loan_detail_box_{segment}",
            )
            acc = latest[latest["loan_id"] == selected_loan].iloc[0]
            hist = panel_full[panel_full["loan_id"] == selected_loan].sort_values("month").tail(12)

            d_left, d_right = st.columns([1.15, 1.35])
            with d_left:
                st.markdown(
                    f"### {acc['loan_id']} &nbsp; {risk_badge_html(acc['risk_band'])}",
                    unsafe_allow_html=True,
                )
                st.caption(f"{acc['branch']} ({acc['state']}, {acc['branch_tier']}) | Originated: {acc['origination_month']}")

                m1, m2, m3 = st.columns(3)
                m1.metric("Stress Score", f"{acc['risk_score_pct']:.1f}%")
                m2.metric("Current DPD", f"{int(acc['dpd'])} days")
                m3.metric("FOIR", f"{acc['foir'] * 100:.1f}%")

                profile_items = {
                    "Sanctioned Amount": format_inr_exact(acc["sanctioned_amount_inr"]),
                    "Outstanding Balance": format_inr_exact(acc["outstanding_balance_inr"]),
                    "Monthly EMI": format_inr_exact(acc["emi_inr"]),
                    "Monthly Income": format_inr_exact(acc["monthly_income_inr"]),
                    "Interest Rate": f"{acc['interest_rate']:.2f}%",
                    "Tenure / Age": f"{int(acc['tenure_months'])}m / {int(acc['loan_age_months'])}m",
                    "CIBIL Score": str(int(acc["cibil_score"])),
                    "Employment": str(acc["employment_type"]),
                    "Collateral": str(acc["collateral_type"]),
                }
                if segment == "personal":
                    profile_items["Employer Stability"] = f"{acc['employer_stability_yrs']:.1f} yrs"
                    profile_items["Unsecured Enquiries (6M)"] = str(int(acc["unsecured_enquiries_6m"]))
                elif segment == "vehicle":
                    profile_items["Vehicle Category"] = str(acc["vehicle_category"])
                    profile_items["Current LTV"] = f"{acc['current_ltv_pct']:.1f}% (Orig: {acc['ltv_origination_pct']:.1f}%)"
                elif segment == "home":
                    profile_items["Property Type"] = str(acc["property_type"])
                    profile_items["Rate Type / Reset"] = f"{acc['rate_type']} (+{int(acc['rate_hike_bps_cumulative'])} bps)"
                    profile_items["Current LTV"] = f"{acc['current_ltv_pct']:.1f}% (Orig: {acc['ltv_origination_pct']:.1f}%)"

                st.dataframe(pd.DataFrame(list(profile_items.items()), columns=["Field", "Value"]), use_container_width=True, hide_index=True)

            with d_right:
                st.markdown('<div class="section-title">Why Flagged? Top Risk Drivers (+pp vs. Healthy Segment Median)</div>', unsafe_allow_html=True)
                drivers = json.loads(acc["driver_details_json"])
                drv_df = pd.DataFrame(drivers)
                drv_df["Direction"] = np.where(drv_df["impact_pp"] >= 0, "Increases Risk", "Lowers Risk")
                drv_chart = (
                    alt.Chart(drv_df)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        y=alt.Y("phrase:N", sort=alt.EncodingSortField(field="impact_pp", order="descending"), title=""),
                        x=alt.X("impact_pp:Q", title="Impact on Stress Probability (percentage points)"),
                        color=alt.Color("Direction:N", scale=alt.Scale(domain=["Increases Risk", "Lowers Risk"], range=["#DC2626", "#16A34A"])),
                        tooltip=["phrase", alt.Tooltip("impact_pp:Q", title="Impact (pp)", format="+.2f")],
                    )
                    .properties(height=250)
                    .configure_axis(gridColor="#E2E8F0")
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(drv_chart, use_container_width=True)

                st.markdown('<div class="section-title">12-Month Payment & Balance Trajectory</div>', unsafe_allow_html=True)
                h_c1, h_c2 = st.columns(2)
                with h_c1:
                    st.altair_chart(clean_line_chart(hist, x="month", y="dpd", y_title="DPD (Days)", height=210), use_container_width=True)
                with h_c2:
                    hist_bal = hist.copy()
                    hist_bal["balance_lakh"] = (hist_bal["outstanding_balance_inr"] / 1e5).round(2)
                    st.altair_chart(clean_line_chart(hist_bal, x="month", y="balance_lakh", y_title="Balance (₹ Lakh)", height=210), use_container_width=True)

            # Interactive What-If Cure / Restructuring Simulator
            with st.expander("Interactive What-If Cure & Restructuring Simulator", expanded=True):
                st.caption("Test how borrower cure actions or EMI relief affect this loan's predicted 3-month stress probability.")
                w1, w2, w3 = st.columns(3)
                emi_relief_pct = w1.slider("EMI Relief / Tenure Stretch (%)", 0, 40, 15, step=5, key=f"wf_emi_{segment}")
                cure_dpd = w2.checkbox("Simulate On-Time Cure (DPD → 0)", value=True, key=f"wf_cure_{segment}")
                clear_bounces = w3.checkbox("No Bounces Next Quarter (3M Bounces → 0)", value=False, key=f"wf_bnc_{segment}")

                feature_cols = cfg["numeric_features"] + cfg["categorical_features"]
                sim_row = pd.DataFrame([acc[feature_cols].to_dict()])
                sim_row["emi_inr"] = sim_row["emi_inr"] * (1.0 - emi_relief_pct / 100.0)
                sim_row["foir"] = np.clip(
                    (sim_row["emi_inr"] + float(acc["existing_emi_inr"])) / max(float(acc["monthly_income_inr"]), 5000.0),
                    0.08,
                    0.95,
                )
                if cure_dpd:
                    sim_row["dpd"] = 0
                    sim_row["dpd_trend_3m"] = min(0, int(acc["dpd_trend_3m"]))
                if clear_bounces:
                    sim_row["bounced_emis_3m"] = 0

                sim_prob = float(champ_model.predict_proba(sim_row[feature_cols])[0, 1] * 100.0)
                sim_band = "High" if sim_prob >= high_cut * 100 else ("Watch" if sim_prob >= watch_cut * 100 else "Low")

                sm1, sm2, sm3 = st.columns(3)
                sm1.metric("Current Stress Score", f"{acc['risk_score_pct']:.1f}%", acc["risk_band"])
                sm2.metric("Post-Action Stress Score", f"{sim_prob:.1f}%", f"{sim_prob - acc['risk_score_pct']:+.1f} pp", delta_color="inverse")
                sm3.metric("Simulated New Band", sim_band, f"Simulated FOIR: {float(sim_row['foir'].iloc[0]) * 100:.1f}%")

    # ---- TAB 5: STRESS SCENARIO ----
    with tabs[4]:
        st.markdown(
            '<div class="disclaimer-box">'
            '<b>Hypothetical Sensitivity Analysis:</b> Choose a macro preset or customize assumptions to evaluate '
            f'how the active <b>{cfg["label"]}</b> book shifts across risk bands. Outputs are illustrative sensitivities only.'
            '</div>',
            unsafe_allow_html=True,
        )

        preset = st.radio(
            "Macro Stress Preset",
            ["Custom", "Mild Slowdown (-10% Income)", "RBI Rate Tightening (+150 bps)", "Severe Shock (-20% Income, +200 bps, Regional +7d DPD)"],
            horizontal=True,
            key=f"preset_{segment}",
        )
        preset_vals = {
            "Custom": (-10, 100, 10, 0),
            "Mild Slowdown (-10% Income)": (-10, 25, 5, 2),
            "RBI Rate Tightening (+150 bps)": (0, 150, 5, 0),
            "Severe Shock (-20% Income, +200 bps, Regional +7d DPD)": (-20, 200, 20, 7),
        }[preset]

        s1, s2, s3, s4 = st.columns(4)
        income_shock = s1.slider("Household Income Shock (%)", -30, 0, preset_vals[0], step=5, key=f"inc_{segment}_{preset}")
        rate_shock = s2.slider("Interest Rate Shock (+bps)", 0, 300, preset_vals[1], step=25, key=f"rate_{segment}_{preset}")
        if segment in ("vehicle", "home"):
            coll_haircut = s3.slider("Collateral Value Haircut (%)", 0, 30, preset_vals[2], step=5, key=f"coll_{segment}_{preset}")
        else:
            coll_haircut = 0
            s3.metric("Collateral Haircut", "N/A (Unsecured)")

        state_opts = ["All States"] + sorted(latest["state"].unique().tolist())
        shock_state = s4.selectbox("Regional DPD Shock Target", state_opts, key=f"st_shk_{segment}")
        dpd_bump = st.slider("Regional DPD Slip Assumption (+days)", 0, 15, preset_vals[3], step=1, key=f"dpd_bmp_{segment}_{preset}")

        if not latest.empty:
            stressed = apply_stress_scenario(
                latest,
                champ_model,
                segment=segment,
                income_shock_pct=float(income_shock),
                rate_shock_bps=int(rate_shock),
                collateral_haircut_pct=float(coll_haircut),
                target_state=shock_state,
                regional_dpd_bump=int(dpd_bump),
            )
            # Apply current user-selected cutoffs to stressed probabilities too
            st_probs = stressed["stressed_risk_score"].to_numpy()
            stressed["stressed_risk_band"] = np.where(
                st_probs >= high_cut, "High", np.where(st_probs >= watch_cut, "Watch", "Low")
            )

            base_flag_pct = float(stressed["risk_band"].isin(["High", "Watch"]).mean() * 100.0)
            st_flag_pct = float(stressed["stressed_risk_band"].isin(["High", "Watch"]).mean() * 100.0)
            base_risk_bal = float(stressed.loc[stressed["risk_band"].isin(["High", "Watch"]), "outstanding_balance_inr"].sum())
            st_risk_bal = float(stressed.loc[stressed["stressed_risk_band"].isin(["High", "Watch"]), "outstanding_balance_inr"].sum())
            base_high_n = int((stressed["risk_band"] == "High").sum())
            st_high_n = int((stressed["stressed_risk_band"] == "High").sum())

            k1, k2, k3 = st.columns(3)
            k1.markdown(
                kpi_card_html(
                    "High + Watch Flagged Share",
                    f"{st_flag_pct:.1f}%",
                    f"Baseline: {base_flag_pct:.1f}% ({st_flag_pct - base_flag_pct:+.1f} pp)",
                ),
                unsafe_allow_html=True,
            )
            k2.markdown(
                kpi_card_html(
                    "High-Risk Accounts",
                    f"{st_high_n:,}",
                    f"Baseline: {base_high_n:,} ({st_high_n - base_high_n:+d} accounts)",
                ),
                unsafe_allow_html=True,
            )
            k3.markdown(
                kpi_card_html(
                    "Flagged Exposure (High + Watch)",
                    format_inr_crore(st_risk_bal),
                    f"Baseline: {format_inr_crore(base_risk_bal)} ({format_inr_crore(st_risk_bal - base_risk_bal)})",
                ),
                unsafe_allow_html=True,
            )

            st.markdown("")
            sc_l, sc_r = st.columns([1.4, 1.0])
            with sc_l:
                st.markdown('<div class="section-title">Baseline vs. Stressed Risk Score (%) by State</div>', unsafe_allow_html=True)
                cmp_state = (
                    stressed.groupby("state", as_index=False)
                    .agg(
                        Baseline=("risk_score_pct", "mean"),
                        Stressed=("stressed_risk_score_pct", "mean"),
                    )
                    .melt(id_vars="state", var_name="Scenario", value_name="Avg Stress Score (%)")
                )
                cmp_chart = (
                    alt.Chart(cmp_state)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X("state:N", title="State", axis=alt.Axis(labelAngle=-30)),
                        xOffset="Scenario:N",
                        y=alt.Y("Avg Stress Score (%):Q", title="Average Predicted Stress Score (%)"),
                        color=alt.Color("Scenario:N", scale=alt.Scale(domain=["Baseline", "Stressed"], range=["#64748B", "#DC2626"])),
                        tooltip=["state", "Scenario", alt.Tooltip("Avg Stress Score (%):Q", format=".1f")],
                    )
                    .properties(height=300)
                    .configure_axis(gridColor="#E2E8F0")
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(cmp_chart, use_container_width=True)

            with sc_r:
                st.markdown('<div class="section-title">Risk Band Migration Matrix (Accounts)</div>', unsafe_allow_html=True)
                mig = pd.crosstab(
                    stressed["risk_band"],
                    stressed["stressed_risk_band"],
                    rownames=["Baseline"],
                    colnames=["Stressed"],
                ).reindex(index=["Low", "Watch", "High"], columns=["Low", "Watch", "High"], fill_value=0)
                st.dataframe(mig, use_container_width=True)

    # ---- TAB 6: METHODOLOGY & GUARDRAILS ----
    with tabs[5]:
        st.markdown("### Outcome Definition & Time-Split Evaluation")
        st.markdown(
            f"""
            - **Early-Warning Target (`early_stress_next_3m`):** Evaluated strictly on active accounts currently at `0–29 DPD`.
              Equals `1` if the loan reaches **30+ DPD** or accumulates **2+ bounced EMIs** over the subsequent 3 months (`t+1` to `t+3`).
            - **Time-Based Split (No Future Leakage):**
              - **Training Window:** `2024-10` to `{TRAIN_END_MONTH}` ({seg_metrics['train_rows']:,} eligible account-months; observed stress rate `{seg_metrics['train_stress_rate_pct']}%`)
              - **Out-of-Time Test Window:** `{TEST_START_MONTH}` to `{TEST_END_MONTH}` ({seg_metrics['test_rows']:,} eligible account-months; observed stress rate `{seg_metrics['test_stress_rate_pct']}%`)
              - **Live Scoring Snapshot:** `{LATEST_SNAPSHOT_MONTH}`
            - **Leakage Controls:** Post-event columns (`restructured_flag`, `write_off_flag`) and future balances are excluded from model inputs.
            """
        )

        st.markdown("### Baseline vs. Tree Model (Out-of-Time Test Performance)")
        m_log = seg_metrics["logistic_regression"]
        m_hgb = seg_metrics["hist_gradient_boosting"]
        comp_df = pd.DataFrame([
            {
                "Model": "Logistic Regression (Baseline)",
                "PR-AUC": m_log["pr_auc"],
                "ROC-AUC": m_log["roc_auc"],
                "Recall @ Top 15% Flagged": f"{m_log['recall_at_top15_pct']:.1f}%",
                "Precision @ Top 15% Flagged": f"{m_log['precision_at_top15_pct']:.1f}%",
                "False Alert Rate @ Top 15%": f"{m_log['false_alert_rate_at_top15_pct']:.1f}%",
            },
            {
                "Model": "HistGradientBoosting (Tree)",
                "PR-AUC": m_hgb["pr_auc"],
                "ROC-AUC": m_hgb["roc_auc"],
                "Recall @ Top 15% Flagged": f"{m_hgb['recall_at_top15_pct']:.1f}%",
                "Precision @ Top 15% Flagged": f"{m_hgb['precision_at_top15_pct']:.1f}%",
                "False Alert Rate @ Top 15%": f"{m_hgb['false_alert_rate_at_top15_pct']:.1f}%",
            },
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.markdown("### Prototype Limitations & Governance")
        st.markdown(
            """
            1. **Synthetic Account Data:** All loan records are simulated to demonstrate realistic Indian banking patterns (FOIR, CIBIL band, EMI bounces, vehicle/home LTV, floating-rate resets). They do not come from a real bank.
            2. **Not a Lending or Regulatory Classification System:** Risk scores prioritize accounts for **human analyst review** only. They do not automate credit approvals/rejections and do not establish regulatory **SMA (Special Mention Account)** or **NPA** classifications under RBI Prudential Norms.
            3. **Segment Separation:** Personal, Vehicle, and Home loans are modeled independently because unsecured cashflow stress, depreciating vehicle LTV, and floating-rate mortgage dynamics behave differently.
            """
        )


def main() -> None:
    metrics = load_model_metrics()
    rbi_ctx = load_rbi_context()

    with st.sidebar:
        st.markdown(f"## 🛡️ {APP_NAME}")
        st.caption(APP_SUBTITLE)

        view_choice = st.radio(
            "Select Portfolio Segment",
            [
                "All Segments (Bank Overview)",
                "Personal Loans",
                "Vehicle Loans",
                "Home Loans",
            ],
            index=0,
        )

        st.divider()
        st.markdown("**Portfolio Filters**")
        ref_df = load_segment_latest("personal")
        all_states = sorted(ref_df["state"].unique().tolist())
        states_sel = st.multiselect("States (leave empty for all)", all_states, default=[])
        tiers_sel = st.multiselect("Branch Tiers (leave empty for all)", ["Metro", "Urban", "Semi-Urban"], default=[])
        dpd_stage_sel = st.selectbox(
            "Account DPD Stage",
            ["All Active Accounts", "Pre-Delinquency Only (0-29 DPD)", "30+ DPD Only"],
            index=0,
        )

        with st.expander("Alert Cutoff Thresholds", expanded=False):
            high_pct = st.slider("High Risk Cutoff (%)", 20, 60, int(RISK_BAND_THRESHOLDS["High"] * 100), step=5)
            watch_pct = st.slider("Watch Risk Cutoff (%)", 5, high_pct - 5, min(int(RISK_BAND_THRESHOLDS["Watch"] * 100), high_pct - 5), step=1)
        high_cut = high_pct / 100.0
        watch_cut = watch_pct / 100.0

        st.divider()
        st.caption(
            "**Disclaimer:** Prototype built on synthetic account-level records + illustrative RBI sector context. "
            "For human review prioritization only — not regulatory SMA/NPA classification."
        )

    seg_map = {
        "Personal Loans": "personal",
        "Vehicle Loans": "vehicle",
        "Home Loans": "home",
    }

    if view_choice == "All Segments (Bank Overview)":
        render_bank_overview(metrics, rbi_ctx, states_sel, tiers_sel, dpd_stage_sel, high_cut, watch_cut)
    else:
        render_segment_dashboard(seg_map[view_choice], metrics, rbi_ctx, states_sel, tiers_sel, dpd_stage_sel, high_cut, watch_cut)


if __name__ == "__main__":
    main()
