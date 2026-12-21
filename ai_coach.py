"""Grounded Gemini Eco-Coach with a deterministic offline fallback."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv

from factors import BENCHMARKS, EMISSION_FACTORS

load_dotenv()

GEMINI_MODEL = "gemini-flash-latest"


def _resolve_api_key(override_key: Optional[str] = None) -> str:
    """Resolve a key in deployment-first order, with an optional user override."""
    try:
        secrets_key = st.secrets.get("GEMINI_API_KEY", "")
        if secrets_key:
            return str(secrets_key).strip()
    except Exception:
        pass

    env_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    if env_key:
        return env_key

    user_key = override_key or st.session_state.get("user_gemini_key", "")
    return user_key.strip() if user_key else ""


def _gemini_error_detail(exc: Exception, api_key: str) -> str:
    """Format actionable API error detail without exposing the configured key."""
    code = getattr(exc, "code", None)
    message = getattr(exc, "message", None) or str(exc)
    if api_key:
        message = message.replace(api_key, "[redacted]")
    prefix = f"{type(exc).__name__} {code}" if code is not None else type(exc).__name__
    return f"{prefix}: {message}"


def _offline_coaching_plan(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic India-calibrated rule engine when Gemini API is unavailable."""
    last_7_total = float(summary.get("last_7_days_total_kg", 0.0))
    daily_avg = float(summary.get("last_7_days_daily_avg_kg", 0.0))
    projected = float(summary.get("projected_month_end_kg", 0.0))
    target = float(summary.get("monthly_target_kg", BENCHMARKS["sustainable_monthly_target_kg"]))
    cat_budget = summary.get("category_vs_budget", {})
    anomalies = summary.get("anomalies", [])

    # Identify highest-overshoot category
    ranked_cats = sorted(
        cat_budget.items(),
        key=lambda kv: kv[1].get("over_budget_kg", 0.0),
        reverse=True,
    )
    key_driver = ranked_cats[0][0] if ranked_cats else "Transport"

    gap = round(projected - target, 1)
    status = "Above Target" if gap > 0 else "On Track"

    anomaly_note = ""
    if anomalies:
        latest = anomalies[0]
        anomaly_note = (
            f" Notably, an anomaly spike on {latest['date']} ({latest['daily_co2e_kg']} kg CO2e) "
            f"was driven by {latest['top_activity']} ({latest['top_activity_co2e_kg']} kg)."
        )

    narrative = (
        f"Over the past 7 days, your footprint totaled {last_7_total:.1f} kg CO2e "
        f"({daily_avg:.2f} kg/day). At your current linear trajectory, your month-end total is "
        f"projected at {projected:.1f} kg CO2e against India's 150.0 kg sustainable benchmark "
        f"({'+' if gap > 0 else ''}{gap} kg variance). Your primary over-budget category is "
        f"{key_driver}.{anomaly_note}"
    )

    # Build top 3 swaps dynamically from actual user activity drivers
    top_activities = summary.get("top_activities_30d", [])
    act_map = {a["activity"]: a for a in top_activities}

    candidate_swaps: List[Dict[str, Any]] = []

    # Transport swap
    if "Diesel Car / SUV" in act_map or "Petrol Car / Cab" in act_map:
        car_kg = act_map.get("Diesel Car / SUV", {}).get("total_co2e_kg", 0.0) + act_map.get(
            "Petrol Car / Cab", {}
        ).get("total_co2e_kg", 0.0)
        savings = round(max(12.0, min(car_kg * 0.65, 36.0)), 1)
        candidate_swaps.append(
            {
                "title": "Shift Cab & Car Trips to Metro / EV Cab",
                "category": "Transport",
                "current_habit": f"Car/Cab travel logged {car_kg:.1f} kg CO2e over 30 days",
                "recommended_swap": "Move 120 km/month of solo Petrol/Diesel cab trips to Metro rail (0.029 vs 0.192 kg/km)",
                "monthly_savings_kg": savings,
                "difficulty": "Easy",
                "rationale": "Urban Indian Metro rail cuts per-km tailpipe + grid CO2e by ~85% compared to petrol cabs.",
            }
        )
    else:
        candidate_swaps.append(
            {
                "title": "Convert Short Two-Wheeler/Auto Hops to Metro + Walk",
                "category": "Transport",
                "current_habit": "Regular petrol two-wheeler & CNG auto commutes",
                "recommended_swap": "Replace 60 km/month of short road hops with Metro/e-mobility",
                "monthly_savings_kg": 9.8,
                "difficulty": "Easy",
                "rationale": "Combining last-mile walking with Metro reduces urban commute emissions by over 50%.",
            }
        )

    # Electricity swap
    ac_kg = act_map.get("Home Air Conditioner (1.5T)", {}).get("total_co2e_kg", 0.0)
    grid_kg = act_map.get("Grid Electricity (CEA India Avg)", {}).get("total_co2e_kg", 0.0)
    elec_savings = round(max(10.5, min((ac_kg + grid_kg) * 0.22, 28.0)), 1)
    candidate_swaps.append(
        {
            "title": "AC 26°C + BLDC Fan Schedule",
            "category": "Electricity",
            "current_habit": f"Home electricity & AC accounted for {grid_kg + ac_kg:.1f} kg CO2e (0.71 kg/kWh CEA grid)",
            "recommended_swap": "Raise AC setpoint from 22°C to 26°C and cut runtime by 1 hr/day using ceiling fan",
            "monthly_savings_kg": elec_savings,
            "difficulty": "Easy",
            "rationale": "India's coal-heavy CEA grid factor (0.71 kg/kWh) makes every saved kWh disproportionately impactful.",
        }
    )

    # Food / Shopping swap
    if "Fast Fashion Apparel" in act_map or "Electronics / Gadget Accessory" in act_map:
        shop_kg = cat_budget.get("Shopping", {}).get("actual_30d_kg", 15.0)
        candidate_swaps.append(
            {
                "title": "30-Day Pause on Fast Fashion & Impulse Parcels",
                "category": "Shopping",
                "current_habit": f"Discretionary shopping totaled {shop_kg:.1f} kg CO2e in 30 days",
                "recommended_swap": "Eliminate 1 fast-fashion purchase/month and consolidate e-commerce deliveries",
                "monthly_savings_kg": 14.3,
                "difficulty": "Medium",
                "rationale": "A single new apparel item carries ~12.5 kg embodied CO2e; mindful consolidation cuts hidden Scope 3.",
            }
        )
    else:
        mutton_kg = act_map.get("Mutton / Red Meat Meal", {}).get("total_co2e_kg", 0.0)
        chicken_kg = act_map.get("Chicken / Fish Meal", {}).get("total_co2e_kg", 0.0)
        food_savings = 16.5 if mutton_kg > 0 else round(max(8.8, chicken_kg * 0.5), 1)
        candidate_swaps.append(
            {
                "title": "Plant-Forward Protein Days (3x/Week)",
                "category": "Food",
                "current_habit": "Frequent meat/poultry & packaged delivery meals",
                "recommended_swap": "Swap 2 meat/delivery meals per week for home-cooked dal-roti Vegetarian Thalis",
                "monthly_savings_kg": food_savings,
                "difficulty": "Medium",
                "rationale": "Indian Vegetarian Thali (0.85 kg) emits 87% less than Mutton (6.40 kg) and 56% less than Chicken (1.95 kg).",
            }
        )

    # Ensure descending savings order
    candidate_swaps.sort(key=lambda x: x["monthly_savings_kg"], reverse=True)

    return {
        "source": "offline-rule-engine",
        "weekly_impact_summary": {
            "headline": f"7-Day Pace: {daily_avg:.1f} kg/day ({status})",
            "total_last_7_days_kg": round(last_7_total, 2),
            "daily_avg_kg": round(daily_avg, 2),
            "status_vs_target": status,
            "key_driver": key_driver,
            "narrative": narrative,
        },
        "top_3_swaps": candidate_swaps[:3],
        "what_if_baseline": {
            "baseline_monthly_kg": projected,
            "target_monthly_kg": target,
            "recommended_ac_cut_hrs": 1.0,
            "recommended_metro_shift_km_wk": 25.0,
            "recommended_veg_swaps_wk": 2.0,
            "recommended_fashion_cut_mo": 1.0,
        },
    }


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_gemini_coach(summary_json: str, api_key: str) -> Dict[str, Any]:
    """Cached Gemini Flash structured JSON recommendation call."""
    summary = json.loads(summary_json)

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    system_prompt = (
        "You are an expert Sustainability & Carbon Analytics Eco-Coach calibrated for India "
        "(CEA grid factor 0.71 kg CO2e/kWh, sustainable personal budget 150 kg CO2e/month). "
        "You MUST ground every number strictly in the provided JSON summary. "
        "Never invent logs or activities not supported by the summary. "
        "Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "weekly_impact_summary": {\n'
        '    "headline": "short title",\n'
        '    "total_last_7_days_kg": float,\n'
        '    "daily_avg_kg": float,\n'
        '    "status_vs_target": "On Track" | "Above Target",\n'
        '    "key_driver": "Electricity" | "Transport" | "Food" | "Shopping",\n'
        '    "narrative": "2-3 concise sentences referencing actual kg values and any spike dates"\n'
        "  },\n"
        '  "top_3_swaps": [\n'
        "    {\n"
        '      "title": "concise swap title",\n'
        '      "category": "Electricity" | "Transport" | "Food" | "Shopping",\n'
        '      "current_habit": "what user is doing based on summary",\n'
        '      "recommended_swap": "concrete India-specific action",\n'
        '      "monthly_savings_kg": float,\n'
        '      "difficulty": "Easy" | "Medium" | "Hard",\n'
        '      "rationale": "1 sentence quantitative explanation"\n'
        "    }\n"
        "  ],\n"
        '  "what_if_baseline": {\n'
        '    "baseline_monthly_kg": float,\n'
        '    "target_monthly_kg": 150.0,\n'
        '    "recommended_ac_cut_hrs": float,\n'
        '    "recommended_metro_shift_km_wk": float,\n'
        '    "recommended_veg_swaps_wk": float,\n'
        '    "recommended_fashion_cut_mo": float\n'
        "  }\n"
        "}"
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=f"Analyze this compact user carbon telemetry JSON and generate the coaching JSON:\n{summary_json}",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )

    parsed = json.loads(response.text)
    if not isinstance(parsed, dict) or "top_3_swaps" not in parsed:
        raise ValueError("Malformed Gemini JSON payload")

    parsed["source"] = GEMINI_MODEL
    return parsed


def generate_eco_coaching(
    summary: Dict[str, Any],
    api_key_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate structured coaching via Gemini Flash, with automatic offline fallback."""
    api_key = _resolve_api_key(api_key_override)
    if not api_key:
        fallback = _offline_coaching_plan(summary)
        fallback["fallback_reason"] = (
            "No Gemini API key is configured in Streamlit secrets or environment variables."
        )
        return fallback

    summary_json = json.dumps(summary, sort_keys=True)
    try:
        return _cached_gemini_coach(summary_json, api_key)
    except Exception as exc:
        fallback = _offline_coaching_plan(summary)
        fallback["fallback_reason"] = (
            f"Gemini API unavailable ({_gemini_error_detail(exc, api_key)}); "
            "using deterministic fallback."
        )
        return fallback


def simulate_what_if(
    baseline_monthly_kg: float,
    ac_hours_cut_per_day: float = 0.0,
    car_km_to_metro_per_week: float = 0.0,
    meat_meals_to_veg_per_week: float = 0.0,
    fast_fashion_items_cut_per_month: float = 0.0,
) -> Dict[str, Any]:
    """Deterministic What-If carbon reduction simulator using India emission factors."""
    ac_factor = EMISSION_FACTORS["Electricity"]["Home Air Conditioner (1.5T)"]["factor"]
    car_factor = EMISSION_FACTORS["Transport"]["Petrol Car / Cab"]["factor"]
    metro_factor = EMISSION_FACTORS["Transport"]["Metro / Local Train"]["factor"]
    chicken_factor = EMISSION_FACTORS["Food"]["Chicken / Fish Meal"]["factor"]
    veg_factor = EMISSION_FACTORS["Food"]["Vegetarian Thali / Meal"]["factor"]
    fashion_factor = EMISSION_FACTORS["Shopping"]["Fast Fashion Apparel"]["factor"]

    savings_ac = ac_hours_cut_per_day * ac_factor * 30.0
    savings_metro = car_km_to_metro_per_week * (car_factor - metro_factor) * 4.3
    savings_diet = meat_meals_to_veg_per_week * (chicken_factor - veg_factor) * 4.3
    savings_shopping = fast_fashion_items_cut_per_month * fashion_factor

    total_savings = round(savings_ac + savings_metro + savings_diet + savings_shopping, 2)
    simulated_total = round(max(0.0, baseline_monthly_kg - total_savings), 2)
    target = BENCHMARKS["sustainable_monthly_target_kg"]

    return {
        "baseline_monthly_kg": round(baseline_monthly_kg, 2),
        "simulated_monthly_kg": simulated_total,
        "total_monthly_savings_kg": total_savings,
        "annualized_savings_kg": round(total_savings * 12.0, 1),
        "target_monthly_kg": target,
        "meets_target": simulated_total <= target,
        "gap_to_target_kg": round(simulated_total - target, 2),
        "breakdown_kg": {
            "AC Optimization": round(savings_ac, 2),
            "Metro Commute Shift": round(savings_metro, 2),
            "Plant-Forward Meals": round(savings_diet, 2),
            "Mindful Shopping": round(savings_shopping, 2),
        },
    }


def ask_eco_coach(
    question: str,
    summary: Dict[str, Any],
    api_key_override: Optional[str] = None,
) -> Dict[str, str]:
    """Answer user questions grounded strictly in the user's compact telemetry summary."""
    q = question.strip()
    if not q:
        return {"answer": "Please enter a question about your emissions, spikes, or reduction plan.", "source": "system"}

    api_key = _resolve_api_key(api_key_override)
    fallback_reason = ""
    if api_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            summary_json = json.dumps(summary, indent=2)
            prompt = (
                "You are an India-calibrated Carbon Footprint Eco-Coach. "
                "Answer the user's question concisely in 3-5 sentences using ONLY the telemetry JSON below "
                "and India CEA grid baseline (0.71 kg CO2e/kWh, target 150 kg/month).\n\n"
                f"USER TELEMETRY:\n{summary_json}\n\n"
                f"USER QUESTION: {q}"
            )
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.3),
            )
            return {"answer": resp.text.strip(), "source": GEMINI_MODEL}
        except Exception as exc:
            fallback_reason = _gemini_error_detail(exc, api_key)
    else:
        fallback_reason = (
            "No Gemini API key is configured in Streamlit secrets or environment variables."
        )

    # Grounded offline Q&A fallback
    q_low = q.lower()
    anomalies = summary.get("anomalies", [])
    projected = summary.get("projected_month_end_kg", 0.0)
    mtd = summary.get("mtd_total_kg", 0.0)
    target = summary.get("monthly_target_kg", 150.0)
    top_acts = summary.get("top_activities_30d", [])
    cat_budget = summary.get("category_vs_budget", {})

    if any(k in q_low for k in ("spike", "anomaly", "why", "high", "jump")):
        if not anomalies:
            ans = (
                f"No abnormal emission spikes above the rolling 7-day threshold (μ + 1.5σ) were detected. "
                f"Your month-to-date footprint is {mtd} kg CO2e, with a projected month-end of {projected} kg."
            )
        else:
            lines = [
                f"- **{a['date']}**: {a['daily_co2e_kg']} kg CO2e (baseline {a['baseline_mean_kg']} kg) — "
                f"driven by **{a['top_activity']}** ({a['top_activity_co2e_kg']} kg, {a['top_activity_share_pct']}% of day)."
                for a in anomalies[:3]
            ]
            ans = "Your rolling 7-day anomaly detector flagged these emission spikes:\n" + "\n".join(lines)
    elif any(k in q_low for k in ("forecast", "month", "target", "150", "budget")):
        gap = round(projected - target, 1)
        status = f"{gap} kg above" if gap > 0 else f"{abs(gap)} kg below"
        ans = (
            f"Your Month-to-Date total is **{mtd} kg CO2e**, and the Linear Regression model projects "
            f"**{projected} kg CO2e** by month-end (R² = {summary.get('forecast_r2', 0)}). "
            f"That puts you **{status}** India's 150 kg sustainable monthly target."
        )
    elif any(k in q_low for k in ("save", "reduce", "swap", "cut", "tip", "recommend")):
        top_str = ", ".join(
            f"{a['activity']} ({a['total_co2e_kg']} kg)" for a in top_acts[:3]
        )
        ans = (
            f"Your top 30-day emission drivers are {top_str or 'logged daily habits'}. "
            f"Cutting 1 hr/day of 1.5T AC saves ~34.2 kg/month (at CEA 0.71 kg/kWh), and shifting "
            f"25 km/week from Petrol Cab to Metro saves ~17.5 kg/month — enough to close a large share of the gap to 150 kg."
        )
    else:
        ranked = sorted(cat_budget.items(), key=lambda kv: kv[1]["actual_30d_kg"], reverse=True)
        top_cat = f"{ranked[0][0]} ({ranked[0][1]['actual_30d_kg']} kg)" if ranked else "N/A"
        ans = (
            f"Over the last 30 days, your total emissions are **{summary.get('last_30_days_total_kg', 0)} kg CO2e** "
            f"(7-day avg: {summary.get('last_7_days_daily_avg_kg', 0)} kg/day). Your largest category is **{top_cat}**, "
            f"and {len(anomalies)} anomaly spike(s) were detected. Try asking about your *spikes*, *month-end forecast*, or *how to hit 150 kg*."
        )

    return {
        "answer": ans,
        "source": "offline-rule-engine",
        "fallback_reason": fallback_reason,
    }
