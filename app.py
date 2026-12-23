"""Streamlit MVP Dashboard: AI-Powered Carbon Footprint Tracker (India)."""

from __future__ import annotations

from datetime import date
from uuid import uuid4

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ai_coach import (
    GEMINI_MODEL,
    ask_eco_coach,
    generate_eco_coaching,
    simulate_what_if,
)
from database import add_log, delete_log, get_all_logs, init_db, seed_demo_data
from export_utils import filter_logs_by_date_range
from factors import (
    BENCHMARKS,
    CATEGORY_COLORS,
    CATEGORY_MONTHLY_BUDGETS,
    calculate_co2e,
    get_activities,
    get_activity_meta,
    get_categories,
)
from ml_engine import (
    build_compact_summary,
    detect_emission_spikes,
    forecast_month_end,
)

# -----------------------------------------------------------------------------
# Page Config & Custom Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="EcoPulse India | AI Carbon Tracker",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .kpi-badge-ok {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        background-color: #DCFCE7;
        color: #166534;
        font-weight: 600;
        font-size: 0.82rem;
    }
    .kpi-badge-warn {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        background-color: #FEE2E2;
        color: #991B1B;
        font-weight: 600;
        font-size: 0.82rem;
    }
    .swap-card {
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        background: rgba(16, 185, 129, 0.04);
        height: 100%;
    }
    .swap-savings {
        font-size: 1.35rem;
        font-weight: 700;
        color: #059669;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Initialize SQLite & Auto-Seed 30 Days of Demo Data on First Run
# -----------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid4())
session_id = st.session_state["session_id"]

init_db()
seed_demo_data(force=False, session_id=session_id)

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []


def handle_log_submit() -> None:
    """Save an activity for this browser session and clear its notes field."""
    activity_date = st.session_state["activity_date"]
    category = st.session_state["category_input"]
    activity = st.session_state["activity_input"]
    quantity = st.session_state["quantity_input"]
    notes = st.session_state["notes_input"]
    meta = get_activity_meta(category, activity)
    co2e_kg = calculate_co2e(category, activity, quantity)

    add_log(
        log_date=activity_date,
        category=category,
        activity=activity,
        quantity=quantity,
        notes=notes,
        session_id=session_id,
    )
    st.session_state["notes_input"] = ""
    st.session_state["log_success_message"] = (
        f"Logged {co2e_kg:.2f} kg CO₂e ({meta['factor']} kg/{meta['unit']})."
    )


# -----------------------------------------------------------------------------
# Sidebar: Activity Logger and Demo Reset
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌿 EcoPulse India")
    st.caption("Longitudinal Carbon Tracker • CEA Grid 0.71 kg CO₂e/kWh")
    st.divider()

    st.subheader("➕ Log Daily Activity")
    st.date_input(
        "Date",
        value=date.today(),
        max_value=date.today(),
        key="activity_date",
    )
    selected_cat = st.selectbox(
        "Category",
        options=get_categories(),
        key="category_input",
    )
    selected_act = st.selectbox(
        "Activity",
        options=get_activities(selected_cat),
        key="activity_input",
    )

    meta = get_activity_meta(selected_cat, selected_act)
    qty_val = st.number_input(
        f"Quantity ({meta['unit']})",
        min_value=0.1,
        max_value=5000.0,
        value=1.0 if meta["unit"] in ("meal", "item", "order", "parcel", "cup", "basket") else 5.0,
        step=0.5,
        key="quantity_input",
    )
    est_co2 = calculate_co2e(selected_cat, selected_act, qty_val)
    st.info(f"Estimated Impact: **{est_co2:.2f} kg CO₂e** ({meta['factor']} kg/{meta['unit']})")

    st.text_input(
        "Notes (optional)",
        placeholder="e.g., Office Metro commute",
        key="notes_input",
    )
    st.button(
        "Log Activity",
        type="primary",
        width="stretch",
        on_click=handle_log_submit,
    )
    if success_message := st.session_state.pop("log_success_message", None):
        st.success(success_message)

    st.divider()
    st.subheader("🔄 Demo Dataset")
    if st.button("Reset Demo Data (30 Days)", width="stretch"):
        inserted = seed_demo_data(force=True, session_id=session_id)
        st.session_state["chat_history"] = []
        st.cache_data.clear()
        st.toast(f"Reset SQLite with {inserted} realistic entries + 2 spikes.")
        st.rerun()

# -----------------------------------------------------------------------------
# Load Data & Run ML Pipeline
# -----------------------------------------------------------------------------
logs_df = get_all_logs(session_id=session_id)
today = date.today()

forecast = forecast_month_end(logs_df, reference_date=today)
spike_report = detect_emission_spikes(logs_df, window=7, sigma_multiplier=1.5)
compact_summary = build_compact_summary(
    logs_df,
    forecast=forecast,
    spike_report=spike_report,
    reference_date=today,
)

# Today's total CO2e
if not logs_df.empty:
    today_co2 = float(logs_df.loc[logs_df["log_date"] == today, "co2e_kg"].sum())
else:
    today_co2 = 0.0

daily_target = BENCHMARKS["sustainable_daily_target_kg"]
monthly_target = BENCHMARKS["sustainable_monthly_target_kg"]

# -----------------------------------------------------------------------------
# Header & Top KPI Row
# -----------------------------------------------------------------------------
st.title("AI-Powered Carbon Footprint Tracker")
st.caption(
    "India-calibrated longitudinal habit tracking • Scikit-Learn forecasting & anomaly detection • "
    "Grounded Gemini Flash Eco-Coach"
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    today_delta = round(today_co2 - daily_target, 2)
    st.metric(
        label="Today's CO₂e",
        value=f"{today_co2:.2f} kg",
        delta=f"{today_delta:+.2f} kg vs {daily_target:.0f} kg/day",
        delta_color="inverse",
    )

with kpi2:
    mtd_val = forecast["mtd_total_kg"]
    st.metric(
        label=f"Month-to-Date ({forecast['days_elapsed']}d)",
        value=f"{mtd_val:.1f} kg",
        delta=f"Cap: {forecast['recommended_daily_cap_kg']:.2f} kg/day left",
        delta_color="off",
    )

with kpi3:
    proj_val = forecast["projected_month_end_kg"]
    proj_delta = round(proj_val - monthly_target, 1)
    st.metric(
        label="ML Projected Month-End",
        value=f"{proj_val:.1f} kg",
        delta=f"{proj_delta:+.1f} kg vs {monthly_target:.0f} kg target",
        delta_color="inverse",
    )

with kpi4:
    spike_count = spike_report["spike_count"]
    if spike_count > 0:
        latest_spike = spike_report["spikes"][0]
        st.metric(
            label="Anomaly Alert Status",
            value=f"{spike_count} Spike{'s' if spike_count > 1 else ''}",
            delta=f"Latest: {latest_spike['date']} ({latest_spike['daily_co2e_kg']} kg)",
            delta_color="inverse",
        )
        st.markdown(
            f'<span class="kpi-badge-warn">⚠ Top Cause: {latest_spike["top_activity"]}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.metric(
            label="Anomaly Alert Status",
            value="0 Spikes",
            delta="All days within μ + 1.5σ",
            delta_color="normal",
        )
        st.markdown('<span class="kpi-badge-ok">✓ Stable Carbon Rhythm</span>', unsafe_allow_html=True)

st.markdown("---")

# -----------------------------------------------------------------------------
# Main Navigation Tabs
# -----------------------------------------------------------------------------
tab1, tab2 = st.tabs(["📊 ML Analytics", "🤖 Gen AI Eco-Coach"])

# =============================================================================
# TAB 1: ML ANALYTICS
# =============================================================================
with tab1:
    daily_df = spike_report["daily_df"]

    col_left, col_right = st.columns([1.65, 1.0], gap="large")

    with col_left:
        st.subheader("Daily Emissions & Rolling Anomaly Detection (μ + 1.5σ)")
        if not daily_df.empty:
            fig_daily = go.Figure()

            # Rolling threshold band
            valid_thresh = daily_df.dropna(subset=["threshold"])
            if not valid_thresh.empty:
                fig_daily.add_trace(
                    go.Scatter(
                        x=valid_thresh["log_date"],
                        y=valid_thresh["threshold"],
                        mode="lines",
                        name="Anomaly Threshold (μ + 1.5σ)",
                        line=dict(color="#F59E0B", width=1.8, dash="dash"),
                    )
                )
                fig_daily.add_trace(
                    go.Scatter(
                        x=valid_thresh["log_date"],
                        y=valid_thresh["rolling_mean"],
                        mode="lines",
                        name="7-Day Rolling Mean (μ)",
                        line=dict(color="#64748B", width=1.5, dash="dot"),
                    )
                )

            # Daily emissions line
            fig_daily.add_trace(
                go.Scatter(
                    x=daily_df["log_date"],
                    y=daily_df["daily_co2e"],
                    mode="lines+markers",
                    name="Daily CO₂e (kg)",
                    line=dict(color="#10B981", width=2.5),
                    marker=dict(size=6, color="#10B981"),
                    customdata=daily_df[["top_activity", "top_activity_co2e"]].fillna("N/A"),
                    hovertemplate=(
                        "<b>%{x}</b><br>"
                        "Daily Total: %{y:.2f} kg CO₂e<br>"
                        "Top Driver: %{customdata[0]} (%{customdata[1]:.2f} kg)<extra></extra>"
                    ),
                )
            )

            # Red spike markers
            spike_pts = daily_df[daily_df["is_spike"]]
            if not spike_pts.empty:
                fig_daily.add_trace(
                    go.Scatter(
                        x=spike_pts["log_date"],
                        y=spike_pts["daily_co2e"],
                        mode="markers+text",
                        name="Detected Spike",
                        marker=dict(color="#EF4444", size=14, symbol="diamond", line=dict(width=1.5, color="#FFFFFF")),
                        text=[f"⚠ {a.split('(')[0].strip()}" for a in spike_pts["top_activity"]],
                        textposition="top center",
                        customdata=spike_pts[["top_activity", "top_activity_co2e", "threshold"]],
                        hovertemplate=(
                            "<b>ANOMALY SPIKE: %{x}</b><br>"
                            "Daily Total: %{y:.2f} kg CO₂e<br>"
                            "Threshold: %{customdata[2]:.2f} kg<br>"
                            "Root Cause: %{customdata[0]} (%{customdata[1]:.2f} kg)<extra></extra>"
                        ),
                    )
                )

            fig_daily.add_hline(
                y=daily_target,
                line_dash="dot",
                line_color="#0EA5E9",
                annotation_text="Sustainable Target (5.0 kg/day)",
                annotation_position="top left",
            )

            max_y = float(max(daily_df["daily_co2e"].max(), valid_thresh["threshold"].max() if not valid_thresh.empty else 10.0))
            fig_daily.update_layout(
                height=460,
                margin=dict(l=65, r=25, t=65, b=70),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.04,
                    xanchor="left",
                    x=0,
                    font=dict(size=10),
                ),
                xaxis=dict(title=dict(text="Date", standoff=14), automargin=True),
                yaxis=dict(
                    title=dict(text="kg CO₂e / day", standoff=14),
                    range=[0, max_y * 1.22],
                    automargin=True,
                ),
                hovermode="x unified",
            )
            st.plotly_chart(fig_daily, width="stretch")
        else:
            st.info("Log at least one activity to visualize daily trends.")

    with col_right:
        st.subheader("30-Day Category Breakdown")
        if not logs_df.empty:
            cat_df = (
                logs_df.groupby("category", as_index=False)["co2e_kg"]
                .sum()
                .sort_values("co2e_kg", ascending=False)
            )
            fig_donut = px.pie(
                cat_df,
                names="category",
                values="co2e_kg",
                hole=0.58,
                color="category",
                color_discrete_map=CATEGORY_COLORS,
            )
            fig_donut.update_traces(
                textposition="inside",
                textinfo="percent+label",
                hovertemplate="<b>%{label}</b><br>%{value:.1f} kg CO₂e (%{percent})<extra></extra>",
            )
            fig_donut.update_layout(
                height=380,
                margin=dict(l=10, r=10, t=20, b=10),
                showlegend=False,
            )
            st.plotly_chart(fig_donut, width="stretch")

    # Row 2: ML Month-End Cumulative Forecast + Spike Breakdown
    col_fc, col_sp = st.columns([1.35, 1.0], gap="large")

    with col_fc:
        st.subheader("Cumulative MTD Trajectory & Linear Regression Forecast")
        traj_df = forecast.get("trajectory_df", pd.DataFrame())
        if not traj_df.empty:
            fig_fc = go.Figure()

            obs_df = traj_df[~traj_df["is_forecast"]]
            fig_fc.add_trace(
                go.Scatter(
                    x=obs_df["log_date"],
                    y=obs_df["cumulative_co2e"],
                    mode="lines+markers",
                    name="Actual Cumulative CO₂e",
                    line=dict(color="#059669", width=3),
                    marker=dict(size=6),
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=traj_df["log_date"],
                    y=traj_df["projected_cumulative_kg"],
                    mode="lines",
                    name=f"ML Linear Projection (R²={forecast['r2_score']:.3f})",
                    line=dict(color="#6366F1", width=2.4, dash="dash"),
                )
            )
            fig_fc.add_hline(
                y=monthly_target,
                line_dash="dot",
                line_color="#EF4444",
                annotation_text=f"India Sustainable Budget ({monthly_target:.0f} kg/mo)",
                annotation_position="top left",
            )
            fig_fc.update_layout(
                height=400,
                margin=dict(l=70, r=25, t=65, b=75),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.04,
                    xanchor="left",
                    x=0,
                    font=dict(size=10),
                ),
                xaxis=dict(title=dict(text="Month Calendar Date", standoff=14), automargin=True),
                yaxis=dict(title=dict(text="Cumulative kg CO₂e", standoff=14), automargin=True),
            )
            st.plotly_chart(fig_fc, width="stretch")
        else:
            st.info(
                f"Early-month projection ({forecast['projected_month_end_kg']:.1f} kg) uses trailing 30-day run rate until >=2 MTD days exist."
            )

    with col_sp:
        st.subheader("Flagged Spike Root Causes")
        if spike_report["spikes"]:
            spike_tbl = pd.DataFrame(spike_report["spikes"])[
                [
                    "date",
                    "daily_co2e_kg",
                    "threshold_kg",
                    "top_category",
                    "top_activity",
                    "top_activity_co2e_kg",
                    "top_activity_share_pct",
                ]
            ].rename(
                columns={
                    "date": "Date",
                    "daily_co2e_kg": "Day Total (kg)",
                    "threshold_kg": "μ+1.5σ Limit",
                    "top_category": "Category",
                    "top_activity": "Root Cause Activity",
                    "top_activity_co2e_kg": "Activity CO₂e",
                    "top_activity_share_pct": "Share %",
                }
            )
            st.dataframe(spike_tbl, width="stretch", hide_index=True)
        else:
            st.success("No abnormal emission spikes detected in the logged history.")

        st.markdown("#### Rolling 30-Day Emissions vs 30-Day Target")
        for cat, budget in CATEGORY_MONTHLY_BUDGETS.items():
            actual = compact_summary["category_vs_budget"].get(cat, {}).get("actual_30d_kg", 0.0)
            ratio = min(actual / budget, 1.0) if budget > 0 else 0.0
            status_txt = f"{actual:.1f} / {budget:.0f} kg"
            st.progress(ratio, text=f"**{cat}**: {status_txt}")

    with st.expander("📋 Recent Activity Logs (Inspect / Delete Entries)"):
        if not logs_df.empty:
            date_range = st.date_input(
                "Export date range",
                value=(logs_df["log_date"].min(), logs_df["log_date"].max()),
                key="export_date_range",
            )
            if isinstance(date_range, tuple):
                start_date = date_range[0] if len(date_range) >= 1 else None
                end_date = date_range[1] if len(date_range) >= 2 else None
            else:
                start_date = end_date = date_range

            if start_date is None or end_date is None:
                st.info("Select both a start and end date to export activity logs.")
            else:
                export_logs = filter_logs_by_date_range(
                    logs_df,
                    start_date,
                    end_date,
                )
                if export_logs.empty:
                    st.info("No activity logs fall within the selected date range.")
                else:
                    export_col1, export_col2 = st.columns(2)
                    export_col1.download_button(
                        "⬇️ Export CSV",
                        data=export_logs.to_csv(index=False).encode("utf-8"),
                        file_name="ecopulse_logs.csv",
                        mime="text/csv",
                        width="stretch",
                    )
                    export_col2.download_button(
                        "⬇️ Export JSON",
                        data=export_logs.to_json(
                            orient="records",
                            indent=2,
                            date_format="iso",
                        ).encode("utf-8"),
                        file_name="ecopulse_logs.json",
                        mime="application/json",
                        width="stretch",
                    )
            recent_view = logs_df.sort_values(["log_date", "id"], ascending=[False, False]).head(25)
            st.dataframe(
                recent_view[["id", "log_date", "category", "activity", "quantity", "unit", "co2e_kg", "notes"]],
                width="stretch",
                hide_index=True,
            )
            del_col1, del_col2 = st.columns([1, 3])
            with del_col1:
                del_id = st.number_input("Log ID to delete", min_value=1, step=1, value=int(recent_view["id"].iloc[0]))
                if st.button("Delete Log Entry"):
                    delete_log(int(del_id), session_id=session_id)
                    st.toast(f"Deleted log #{int(del_id)}")
                    st.rerun()
        else:
            st.info("No activity logs to export yet.")

    with st.expander("📚 Methodology & Emission Sources"):
        st.markdown(
            "Emission factors are tracking estimates calibrated for this project; they are not "
            "audited measurements. Published sources below provide methodology and context, not "
            "necessarily the exact per-activity coefficient used by the app."
        )
        sources_df = pd.DataFrame(
            [
                {
                    "Area": "Electricity",
                    "Source": "Central Electricity Authority (CEA), CO₂ Baseline Database for the Indian Power Sector",
                    "Year / applicability": "Edition not pinned; app uses 0.71 kg CO₂e/kWh as a project input.",
                    "How used": "Indian grid-factor reference; app currently uses 0.71 kg CO₂e/kWh.",
                },
                {
                    "Area": "Transport",
                    "Source": "IPCC Guidelines for National Greenhouse Gas Inventories and 2019 Refinement",
                    "Year / applicability": "2006; 2019. Modal values in the app are project estimates.",
                    "How used": "Combustion-accounting methodology; app modal per-km values are project estimates.",
                },
                {
                    "Area": "Food",
                    "Source": "Poore & Nemecek, Science, DOI: 10.1126/science.aaq0216",
                    "Year / applicability": "2018. App meal-specific India values are illustrative estimates.",
                    "How used": "Global food life-cycle context; app meal-specific India values are illustrative estimates.",
                },
                {
                    "Area": "Shopping",
                    "Source": "No single source is assigned to each app coefficient",
                    "Year / applicability": "Not applicable; factors are project estimates.",
                    "How used": "Embodied-goods and delivery estimates are illustrative; see factors.py descriptions.",
                },
            ]
        )
        st.dataframe(sources_df, width="stretch", hide_index=True)

# =============================================================================
# TAB 2: GEN AI ECO-COACH
# =============================================================================
with tab2:
    coaching = generate_eco_coaching(compact_summary)
    source_label = coaching.get("source", "offline-rule-engine")

    if source_label == GEMINI_MODEL:
        st.success(f"Status: Gemini Live API ({source_label})")
    else:
        st.warning(f"Status: Offline Rule-Engine ({source_label})")
    st.caption("Grounded on compact telemetry summary; raw database rows are not sent.")
    if fallback_reason := coaching.get("fallback_reason"):
        with st.expander("Gemini status details"):
            st.code(fallback_reason)

    # 1. Weekly Impact Summary
    weekly = coaching.get("weekly_impact_summary", {})
    st.subheader(f"🗓️ {weekly.get('headline', 'Weekly Impact Summary')}")
    st.info(weekly.get("narrative", "Log activities to receive your weekly carbon impact analysis."))

    # 2. Top 3 Personalized Habit Swaps
    st.subheader("🎯 Top 3 Personalized Habit Swaps")
    swaps = coaching.get("top_3_swaps", [])
    if swaps:
        swap_cols = st.columns(len(swaps))
        for idx, swap in enumerate(swaps):
            with swap_cols[idx]:
                st.markdown(
                    f"""
                    <div class="swap-card">
                        <div style="font-size:0.8rem; opacity:0.8; font-weight:600;">
                            {swap.get('category', 'General')} • {swap.get('difficulty', 'Easy')}
                        </div>
                        <h4 style="margin:0.35rem 0;">{swap.get('title', '')}</h4>
                        <div class="swap-savings">-{float(swap.get('monthly_savings_kg', 0.0)):.1f} kg CO₂e/mo</div>
                        <p style="font-size:0.88rem; margin-top:0.5rem;">
                            <b>Current:</b> {swap.get('current_habit', '')}<br/>
                            <b>Swap:</b> {swap.get('recommended_swap', '')}
                        </p>
                        <p style="font-size:0.82rem; opacity:0.85; margin-bottom:0;">
                            {swap.get('rationale', '')}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("---")

    # 3. Interactive What-If Scenario Simulator
    st.subheader("🎛️ Interactive 'What-If' Scenario Simulator")
    what_if_defaults = coaching.get("what_if_baseline", {})
    baseline_kg = float(what_if_defaults.get("baseline_monthly_kg", forecast["projected_month_end_kg"]) or 180.0)

    sim_c1, sim_c2 = st.columns([1.1, 1.0], gap="large")
    with sim_c1:
        ac_cut = st.slider(
            "Reduce 1.5T AC runtime (hours/day)",
            min_value=0.0,
            max_value=5.0,
            value=float(min(5.0, what_if_defaults.get("recommended_ac_cut_hrs", 1.0))),
            step=0.5,
        )
        metro_shift = st.slider(
            "Shift Petrol Car/Cab trips to Metro (km/week)",
            min_value=0.0,
            max_value=120.0,
            value=float(min(120.0, what_if_defaults.get("recommended_metro_shift_km_wk", 25.0))),
            step=5.0,
        )
        veg_swaps = st.slider(
            "Swap Meat meals for Veg Thali (meals/week)",
            min_value=0.0,
            max_value=7.0,
            value=float(min(7.0, what_if_defaults.get("recommended_veg_swaps_wk", 2.0))),
            step=1.0,
        )
        fashion_cut = st.slider(
            "Skip Fast Fashion purchases (items/month)",
            min_value=0.0,
            max_value=4.0,
            value=float(min(4.0, what_if_defaults.get("recommended_fashion_cut_mo", 1.0))),
            step=1.0,
        )

    sim_result = simulate_what_if(
        baseline_monthly_kg=baseline_kg,
        ac_hours_cut_per_day=ac_cut,
        car_km_to_metro_per_week=metro_shift,
        meat_meals_to_veg_per_week=veg_swaps,
        fast_fashion_items_cut_per_month=fashion_cut,
    )

    with sim_c2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Current Projection", f"{sim_result['baseline_monthly_kg']:.1f} kg")
        m2.metric(
            "Simulated Total",
            f"{sim_result['simulated_monthly_kg']:.1f} kg",
            delta=f"-{sim_result['total_monthly_savings_kg']:.1f} kg/mo",
            delta_color="normal",
        )
        m3.metric(
            "Annualized Savings",
            f"{sim_result['annualized_savings_kg']:.0f} kg/yr",
            delta="Target Met!" if sim_result["meets_target"] else f"{sim_result['gap_to_target_kg']:+.1f} kg vs 150",
            delta_color="normal" if sim_result["meets_target"] else "inverse",
        )

        comp_df = pd.DataFrame(
            {
                "Scenario": ["Baseline Projection", "Simulated What-If", "India 150 kg Target"],
                "Monthly CO2e (kg)": [
                    sim_result["baseline_monthly_kg"],
                    sim_result["simulated_monthly_kg"],
                    sim_result["target_monthly_kg"],
                ],
            }
        )
        fig_sim = px.bar(
            comp_df,
            x="Scenario",
            y="Monthly CO2e (kg)",
            color="Scenario",
            color_discrete_sequence=["#EF4444", "#10B981", "#0EA5E9"],
            text_auto=".1f",
        )
        fig_sim.update_layout(height=250, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_sim, width="stretch")

    st.markdown("---")

    # 4. Grounded Q&A Chat Box
    st.subheader("💬 Grounded Eco-Coach Q&A")
    q_cols = st.columns(3)
    quick_q = None
    if q_cols[0].button("Spike Causes", width="stretch"):
        quick_q = "Why did my emissions spike recently and which activity caused it?"
    if q_cols[1].button("150 kg Target?", width="stretch"):
        quick_q = "Will I meet India's 150 kg monthly target based on my forecast?"
    if q_cols[2].button("Cut 25 kg Fast", width="stretch"):
        quick_q = "What is the fastest way for me to save 25 kg CO2e this month?"

    with st.form("eco_chat_form", clear_on_submit=True):
        user_q = st.text_input(
            "Ask about your emissions, spikes, or savings plan",
            placeholder="e.g., How much can I save by switching my cab trips to Metro?",
        )
        submitted_q = st.form_submit_button("Ask Eco-Coach", type="primary")

    final_q = quick_q or (user_q if submitted_q else None)
    if final_q:
        reply = ask_eco_coach(final_q, compact_summary)
        st.session_state["chat_history"].append(
            {
                "question": final_q,
                "answer": reply["answer"],
                "source": reply["source"],
                "fallback_reason": reply.get("fallback_reason", ""),
            }
        )

    for item in reversed(st.session_state["chat_history"][-5:]):
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            st.write(item["answer"])
            st.caption(f"Source: `{item['source']}`")
            if item.get("fallback_reason"):
                st.caption(f"Gemini unavailable: {item['fallback_reason']}")
