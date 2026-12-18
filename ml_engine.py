"""Time-series ML forecasting and rolling anomaly spike detection engine."""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

from factors import BENCHMARKS, CATEGORY_MONTHLY_BUDGETS


def _prepare_daily_series(
    df: pd.DataFrame,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> pd.DataFrame:
    """Aggregate activity logs into a continuous daily CO2e time series."""
    if df.empty:
        return pd.DataFrame(columns=["log_date", "daily_co2e"])

    work = df.copy()
    work["log_date"] = pd.to_datetime(work["log_date"]).dt.date

    min_d = start_date or work["log_date"].min()
    max_d = end_date or work["log_date"].max()
    if min_d > max_d:
        min_d, max_d = max_d, min_d

    full_dates = pd.date_range(start=min_d, end=max_d, freq="D").date
    daily = (
        work.groupby("log_date", as_index=False)["co2e_kg"]
        .sum()
        .rename(columns={"co2e_kg": "daily_co2e"})
    )

    grid = pd.DataFrame({"log_date": full_dates}).merge(daily, on="log_date", how="left")
    grid["daily_co2e"] = grid["daily_co2e"].fillna(0.0).astype(float)
    return grid


def forecast_month_end(
    df: pd.DataFrame,
    reference_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Forecast month-end CO2e using LinearRegression on daily cumulative emissions.

    Fits y = m * day_of_month + b on Month-to-Date (MTD) cumulative emissions and
    extrapolates to the final calendar day of the reference month.
    """
    ref = reference_date or date.today()
    month_start = ref.replace(day=1)
    days_in_month = calendar.monthrange(ref.year, ref.month)[1]
    month_end = ref.replace(day=days_in_month)
    target_kg = BENCHMARKS["sustainable_monthly_target_kg"]

    if df.empty:
        return {
            "status": "no_data",
            "reference_date": ref.isoformat(),
            "days_elapsed": 0,
            "days_in_month": days_in_month,
            "mtd_total_kg": 0.0,
            "projected_month_end_kg": 0.0,
            "r2_score": 0.0,
            "mae_kg": 0.0,
            "daily_rate_kg": 0.0,
            "intercept_kg": 0.0,
            "vs_target_kg": -target_kg,
            "on_track": True,
            "recommended_daily_cap_kg": round(target_kg / days_in_month, 2),
            "trajectory_df": pd.DataFrame(),
        }

    work = df.copy()
    work["log_date"] = pd.to_datetime(work["log_date"]).dt.date
    mtd_logs = work[(work["log_date"] >= month_start) & (work["log_date"] <= ref)]

    # Build continuous daily grid for MTD
    mtd_end = max(ref, mtd_logs["log_date"].max()) if not mtd_logs.empty else ref
    mtd_end = min(mtd_end, month_end)
    daily_mtd = _prepare_daily_series(mtd_logs, start_date=month_start, end_date=mtd_end)

    if daily_mtd.empty or len(daily_mtd) < 2:
        # Fallback when running on day 1 of a month: scale recent 30-day mean
        recent_daily = _prepare_daily_series(work)
        avg_daily = float(recent_daily["daily_co2e"].tail(30).mean()) if not recent_daily.empty else 0.0
        mtd_total = float(daily_mtd["daily_co2e"].sum()) if not daily_mtd.empty else 0.0
        projected = round(max(mtd_total, avg_daily * days_in_month), 2)
        return {
            "status": "early_month_fallback",
            "reference_date": ref.isoformat(),
            "days_elapsed": len(daily_mtd),
            "days_in_month": days_in_month,
            "mtd_total_kg": round(mtd_total, 2),
            "projected_month_end_kg": projected,
            "r2_score": 0.0,
            "mae_kg": 0.0,
            "daily_rate_kg": round(avg_daily, 2),
            "intercept_kg": 0.0,
            "vs_target_kg": round(projected - target_kg, 2),
            "on_track": projected <= target_kg,
            "recommended_daily_cap_kg": round(
                max(0.0, target_kg - mtd_total) / max(1, days_in_month - len(daily_mtd)), 2
            ),
            "trajectory_df": pd.DataFrame(),
        }

    daily_mtd["day_num"] = np.arange(1, len(daily_mtd) + 1)
    daily_mtd["cumulative_co2e"] = daily_mtd["daily_co2e"].cumsum()

    X = daily_mtd[["day_num"]].values
    y = daily_mtd["cumulative_co2e"].values

    model = LinearRegression()
    model.fit(X, y)
    y_pred_obs = model.predict(X)

    r2 = float(r2_score(y, y_pred_obs)) if np.var(y) > 1e-9 else 1.0
    mae = float(mean_absolute_error(y, y_pred_obs))

    # Full month day grid for plotting actual vs regression projection
    all_days = np.arange(1, days_in_month + 1)
    all_dates = [month_start + timedelta(days=int(d - 1)) for d in all_days]
    y_pred_full = model.predict(all_days.reshape(-1, 1))

    # Anchor projected month-end to be at least current MTD cumulative
    mtd_total = float(y[-1])
    raw_projected = float(y_pred_full[-1])
    projected_total = max(mtd_total, raw_projected)

    trajectory_df = pd.DataFrame(
        {
            "log_date": all_dates,
            "day_num": all_days,
            "projected_cumulative_kg": np.round(np.maximum(y_pred_full, 0.0), 2),
        }
    ).merge(
        daily_mtd[["log_date", "daily_co2e", "cumulative_co2e"]],
        on="log_date",
        how="left",
    )
    trajectory_df["is_forecast"] = trajectory_df["cumulative_co2e"].isna()

    days_elapsed = len(daily_mtd)
    remaining_days = max(1, days_in_month - days_elapsed)
    recommended_daily_cap = max(0.0, target_kg - mtd_total) / remaining_days

    return {
        "status": "linear_regression_ok",
        "reference_date": ref.isoformat(),
        "days_elapsed": days_elapsed,
        "days_in_month": days_in_month,
        "mtd_total_kg": round(mtd_total, 2),
        "projected_month_end_kg": round(projected_total, 2),
        "r2_score": round(r2, 4),
        "mae_kg": round(mae, 2),
        "daily_rate_kg": round(float(model.coef_[0]), 2),
        "intercept_kg": round(float(model.intercept_), 2),
        "vs_target_kg": round(projected_total - target_kg, 2),
        "on_track": projected_total <= target_kg,
        "recommended_daily_cap_kg": round(recommended_daily_cap, 2),
        "trajectory_df": trajectory_df,
    }


def detect_emission_spikes(
    df: pd.DataFrame,
    window: int = 7,
    sigma_multiplier: float = 1.5,
) -> Dict[str, Any]:
    """Detect abnormal daily emission spikes using a rolling 7-day (mu + 1.5*sigma) threshold.

    Uses the trailing 7-day causal window (shifted by 1 day) so an extreme spike
    does not inflate its own baseline standard deviation.
    """
    if df.empty:
        return {
            "daily_df": pd.DataFrame(),
            "spikes": [],
            "spike_count": 0,
            "window_days": window,
            "sigma_multiplier": sigma_multiplier,
        }

    work = df.copy()
    work["log_date"] = pd.to_datetime(work["log_date"]).dt.date
    daily = _prepare_daily_series(work)

    # Shifted 7-day rolling baseline (prior 7 days)
    eff_min_periods = window if len(daily) > window else min(3, window)
    shifted = daily["daily_co2e"].shift(1)
    rolling_mean = shifted.rolling(window=window, min_periods=eff_min_periods).mean()
    rolling_std = shifted.rolling(window=window, min_periods=eff_min_periods).std(ddof=0)

    # Floor sigma at 0.35 kg to prevent micro-variance false alarms on ultra-steady weeks
    effective_std = rolling_std.fillna(0.0).clip(lower=0.35)
    threshold = rolling_mean + sigma_multiplier * effective_std

    daily["rolling_mean"] = rolling_mean.round(2)
    daily["rolling_std"] = rolling_std.round(2)
    daily["threshold"] = threshold.round(2)
    daily["z_score"] = np.where(
        rolling_mean.notna(),
        (daily["daily_co2e"] - rolling_mean) / effective_std,
        0.0,
    ).round(2)

    # Flag day as spike if it exceeds rolling (mu + 1.5*sigma) AND exceeds daily sustainable target
    daily["is_spike"] = (
        daily["threshold"].notna()
        & (daily["daily_co2e"] > daily["threshold"])
        & (daily["daily_co2e"] > BENCHMARKS["sustainable_daily_target_kg"])
    )

    # Pinpoint exact top-emitting activity per day
    top_idx = work.groupby("log_date")["co2e_kg"].idxmax()
    top_activities = work.loc[
        top_idx, ["log_date", "category", "activity", "co2e_kg", "quantity", "unit", "notes"]
    ].rename(
        columns={
            "category": "top_category",
            "activity": "top_activity",
            "co2e_kg": "top_activity_co2e",
            "quantity": "top_quantity",
            "unit": "top_unit",
            "notes": "top_notes",
        }
    )
    daily = daily.merge(top_activities, on="log_date", how="left")

    spikes: List[Dict[str, Any]] = []
    spike_rows = daily[daily["is_spike"]].sort_values("log_date", ascending=False)
    for _, row in spike_rows.iterrows():
        day_total = float(row["daily_co2e"])
        top_co2 = float(row["top_activity_co2e"]) if pd.notna(row["top_activity_co2e"]) else 0.0
        share_pct = round((top_co2 / day_total) * 100.0, 1) if day_total > 0 else 0.0
        spikes.append(
            {
                "date": row["log_date"].isoformat(),
                "daily_co2e_kg": round(day_total, 2),
                "baseline_mean_kg": round(float(row["rolling_mean"]), 2),
                "threshold_kg": round(float(row["threshold"]), 2),
                "excess_kg": round(day_total - float(row["rolling_mean"]), 2),
                "z_score": float(row["z_score"]),
                "top_category": str(row["top_category"]),
                "top_activity": str(row["top_activity"]),
                "top_activity_co2e_kg": round(top_co2, 2),
                "top_activity_share_pct": share_pct,
                "top_quantity": float(row["top_quantity"]) if pd.notna(row["top_quantity"]) else 0.0,
                "top_unit": str(row["top_unit"]) if pd.notna(row["top_unit"]) else "",
            }
        )

    return {
        "daily_df": daily,
        "spikes": spikes,
        "spike_count": len(spikes),
        "window_days": window,
        "sigma_multiplier": sigma_multiplier,
    }


def build_compact_summary(
    df: pd.DataFrame,
    forecast: Dict[str, Any],
    spike_report: Dict[str, Any],
    reference_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Produce a token-efficient JSON summary of emissions & anomalies for Gen AI grounding.

    Never sends raw SQLite row dumps; sends only aggregated metrics, top drivers,
    and detected anomaly records.
    """
    ref = reference_date or date.today()
    if df.empty:
        return {
            "reference_date": ref.isoformat(),
            "monthly_target_kg": BENCHMARKS["sustainable_monthly_target_kg"],
            "last_7_days_total_kg": 0.0,
            "last_7_days_daily_avg_kg": 0.0,
            "mtd_total_kg": 0.0,
            "projected_month_end_kg": 0.0,
            "r2_score": 0.0,
            "category_totals_30d_kg": {},
            "top_activities_30d": [],
            "anomalies": [],
        }

    work = df.copy()
    work["log_date"] = pd.to_datetime(work["log_date"]).dt.date

    last_7_start = ref - timedelta(days=6)
    last_30_start = ref - timedelta(days=29)

    df_7 = work[(work["log_date"] >= last_7_start) & (work["log_date"] <= ref)]
    df_30 = work[(work["log_date"] >= last_30_start) & (work["log_date"] <= ref)]

    last_7_total = round(float(df_7["co2e_kg"].sum()), 2)
    last_30_total = round(float(df_30["co2e_kg"].sum()), 2)

    cat_totals = (
        df_30.groupby("category")["co2e_kg"]
        .sum()
        .round(2)
        .sort_values(ascending=False)
        .to_dict()
    )

    category_vs_budget = {
        cat: {
            "actual_30d_kg": round(float(cat_totals.get(cat, 0.0)), 2),
            "budget_kg": budget,
            "over_budget_kg": round(float(cat_totals.get(cat, 0.0)) - budget, 2),
        }
        for cat, budget in CATEGORY_MONTHLY_BUDGETS.items()
    }

    top_acts_df = (
        df_30.groupby(["category", "activity"], as_index=False)
        .agg(total_co2e_kg=("co2e_kg", "sum"), total_qty=("quantity", "sum"), logs=("id", "count"))
        .sort_values("total_co2e_kg", ascending=False)
        .head(6)
    )
    top_activities = [
        {
            "category": str(r["category"]),
            "activity": str(r["activity"]),
            "total_co2e_kg": round(float(r["total_co2e_kg"]), 2),
            "total_quantity": round(float(r["total_qty"]), 2),
            "entries": int(r["logs"]),
        }
        for _, r in top_acts_df.iterrows()
    ]

    return {
        "region": "India (CEA Grid 0.71 kg CO2e/kWh)",
        "reference_date": ref.isoformat(),
        "monthly_target_kg": BENCHMARKS["sustainable_monthly_target_kg"],
        "last_7_days_total_kg": last_7_total,
        "last_7_days_daily_avg_kg": round(last_7_total / 7.0, 2),
        "last_30_days_total_kg": last_30_total,
        "mtd_total_kg": forecast.get("mtd_total_kg", 0.0),
        "projected_month_end_kg": forecast.get("projected_month_end_kg", 0.0),
        "forecast_r2": forecast.get("r2_score", 0.0),
        "forecast_mae_kg": forecast.get("mae_kg", 0.0),
        "category_vs_budget": category_vs_budget,
        "top_activities_30d": top_activities,
        "anomalies": spike_report.get("spikes", [])[:5],
    }
