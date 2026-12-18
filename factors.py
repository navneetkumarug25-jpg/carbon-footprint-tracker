"""India-calibrated emission factors and sustainability benchmarks.

Sources & calibration notes:
- Electricity: Central Electricity Authority (CEA) India CO2 Baseline Database
  weighted average grid emission factor = 0.71 kg CO2e / kWh.
- Transport, Food, and Shopping: India-specific modal averages (IPCC / India GHG
  Platform / MoEFCC-aligned per-unit factors).
- Monthly personal sustainable target: 150.0 kg CO2e / month (~1.8 t CO2e / year),
  consistent with 1.5°C-aligned equitable personal carbon budgets.
"""

from __future__ import annotations

from typing import Dict, List, TypedDict


class ActivityFactor(TypedDict):
    unit: str
    factor: float
    description: str
    low_carbon_alt: str


# Nested mapping: Category -> Activity Name -> Factor Metadata
EMISSION_FACTORS: Dict[str, Dict[str, ActivityFactor]] = {
    "Electricity": {
        "Grid Electricity (CEA India Avg)": {
            "unit": "kWh",
            "factor": 0.71,
            "description": "CEA India weighted grid average (coal-heavy mix)",
            "low_carbon_alt": "Shift AC to 26°C / BLDC fan or rooftop solar",
        },
        "Home Air Conditioner (1.5T)": {
            "unit": "hours",
            "factor": 1.14,  # ~1.6 kWh/hr * 0.71 kg/kWh
            "description": "Typical 1.5-ton inverter/non-inverter split AC (~1.6 kWh/hr)",
            "low_carbon_alt": "Set thermostat to 26°C + ceiling fan (cuts load ~25%)",
        },
        "Diesel Generator Backup": {
            "unit": "hours",
            "factor": 2.15,
            "description": "Residential DG backup allocation (~0.8 L diesel/hr eq.)",
            "low_carbon_alt": "Use inverter + lithium battery backup instead of DG",
        },
        "LPG Cooking Gas": {
            "unit": "kg",
            "factor": 2.98,
            "description": "Domestic LPG cylinder combustion (~14.2 kg standard cylinder)",
            "low_carbon_alt": "Induction cooktop powered by solar/efficient grid",
        },
    },
    "Transport": {
        "Petrol Car / Cab": {
            "unit": "km",
            "factor": 0.192,
            "description": "Hatchback/sedan petrol car or solo ride-hail cab",
            "low_carbon_alt": "Metro / suburban rail or shared cab/EV cab",
        },
        "Diesel Car / SUV": {
            "unit": "km",
            "factor": 0.225,
            "description": "Mid-size diesel SUV / MUV",
            "low_carbon_alt": "Metro / EV cab or carpool",
        },
        "Petrol Two-Wheeler": {
            "unit": "km",
            "factor": 0.058,
            "description": "110-150cc Indian commuter motorcycle/scooter",
            "low_carbon_alt": "Electric scooter or bicycle for <5 km trips",
        },
        "Auto Rickshaw (CNG)": {
            "unit": "km",
            "factor": 0.068,
            "description": "Standard urban CNG three-wheeler",
            "low_carbon_alt": "Shared e-rickshaw or Metro feeder bus",
        },
        "City Bus (AC/Non-AC)": {
            "unit": "km",
            "factor": 0.042,
            "description": "Per-passenger urban public bus (DTC/BEST/BMTC avg)",
            "low_carbon_alt": "Metro rail or e-bus",
        },
        "Metro / Local Train": {
            "unit": "km",
            "factor": 0.029,
            "description": "Electric urban metro / suburban rail per passenger-km",
            "low_carbon_alt": "Walking or cycling for short last-mile hops",
        },
        "Domestic Flight (Economy)": {
            "unit": "km",
            "factor": 0.155,
            "description": "Short/medium-haul Indian domestic aviation per pkm",
            "low_carbon_alt": "Vande Bharat / AC overnight rail for <600 km",
        },
        "Electric Scooter / EV Cab": {
            "unit": "km",
            "factor": 0.024,
            "description": "Grid-charged EV (at 0.71 kg CO2e/kWh India grid)",
            "low_carbon_alt": "Bicycle or walking for short errands",
        },
    },
    "Food": {
        "Vegetarian Thali / Meal": {
            "unit": "meals",
            "factor": 0.85,
            "description": "Dal, roti/rice, seasonal sabzi, curd",
            "low_carbon_alt": "Local millet/lentil-based plant meal",
        },
        "Vegan Plant-Based Meal": {
            "unit": "meals",
            "factor": 0.52,
            "description": "Zero-dairy Indian plant-forward meal",
            "low_carbon_alt": "Already optimal low-carbon diet choice",
        },
        "Eggetarian Meal": {
            "unit": "meals",
            "factor": 1.18,
            "description": "Vegetarian base + eggs",
            "low_carbon_alt": "Swap 2 meals/week to dal/chana plant protein",
        },
        "Chicken / Fish Meal": {
            "unit": "meals",
            "factor": 1.95,
            "description": "Poultry or local fish curry with rice/roti",
            "low_carbon_alt": "Replace with soya/paneer-free dal or veg thali",
        },
        "Mutton / Red Meat Meal": {
            "unit": "meals",
            "factor": 6.40,
            "description": "High-methane ruminant meat meal (mutton/lamb)",
            "low_carbon_alt": "Swap to chicken or plant protein (saves ~4.5-5.5 kg/meal)",
        },
        "Milk / Dairy Beverage": {
            "unit": "cups",
            "factor": 0.36,
            "description": "250 ml dairy milk, chai, or filter coffee",
            "low_carbon_alt": "Black coffee/chai or oat/soy milk",
        },
        "Restaurant Food Delivery": {
            "unit": "orders",
            "factor": 1.35,
            "description": "Single-use packaging + last-mile two-wheeler delivery overhead",
            "low_carbon_alt": "Home-cooked batch meals or dine-in pickup",
        },
    },
    "Shopping": {
        "Fast Fashion Apparel": {
            "unit": "items",
            "factor": 12.50,
            "description": "New cotton/polyester shirt, jeans, or dress lifecycle",
            "low_carbon_alt": "Thrift, swap, or extend wear cycle to >30 uses",
        },
        "Online E-Commerce Parcel": {
            "unit": "parcels",
            "factor": 1.80,
            "description": "Corrugated/plastic packaging + express hub logistics",
            "low_carbon_alt": "Consolidate orders into weekly delivery or buy locally",
        },
        "Electronics / Gadget Accessory": {
            "unit": "items",
            "factor": 18.00,
            "description": "Small consumer electronics / charger / earbuds embodied CO2e",
            "low_carbon_alt": "Repair existing device or buy refurbished",
        },
        "Groceries & Household Essentials": {
            "unit": "baskets",
            "factor": 2.40,
            "description": "Weekly packaged FMCG & household consumables basket",
            "low_carbon_alt": "Refillable/bulk local kirana staples without plastic",
        },
        "Secondhand / Repaired Item": {
            "unit": "items",
            "factor": 1.10,
            "description": "Refurbished or pre-owned item (90%+ embodied savings)",
            "low_carbon_alt": "Already a circular-economy best practice",
        },
    },
}

BENCHMARKS: Dict[str, float] = {
    "sustainable_monthly_target_kg": 150.0,
    "sustainable_daily_target_kg": 5.0,
    "india_urban_avg_monthly_kg": 210.0,
    "india_national_per_capita_monthly_kg": 167.0,
    "global_avg_monthly_kg": 400.0,
    "cea_grid_factor_kg_per_kwh": 0.71,
}

CATEGORY_MONTHLY_BUDGETS: Dict[str, float] = {
    "Electricity": 48.0,
    "Transport": 45.0,
    "Food": 42.0,
    "Shopping": 15.0,
}

CATEGORY_COLORS: Dict[str, str] = {
    "Electricity": "#F59E0B",
    "Transport": "#3B82F6",
    "Food": "#10B981",
    "Shopping": "#8B5CF6",
}


def get_categories() -> List[str]:
    """Return ordered list of supported emission categories."""
    return list(EMISSION_FACTORS.keys())


def get_activities(category: str) -> List[str]:
    """Return activity names for a given category."""
    return list(EMISSION_FACTORS.get(category, {}).keys())


def get_activity_meta(category: str, activity: str) -> ActivityFactor:
    """Return factor metadata for a category and activity."""
    return EMISSION_FACTORS[category][activity]


def calculate_co2e(category: str, activity: str, quantity: float) -> float:
    """Compute kg CO2e rounded to 3 decimal places."""
    if quantity < 0:
        raise ValueError("Quantity must be non-negative.")
    factor = EMISSION_FACTORS[category][activity]["factor"]
    return round(float(quantity) * float(factor), 3)
