"""SQLite persistence layer and realistic 30-day Indian demo data seeder."""

from __future__ import annotations

import os
import sqlite3
from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from factors import calculate_co2e, get_activity_meta

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "carbon_tracker.db")


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection with foreign keys and row factory enabled."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    """Create the activity_logs table if it does not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                log_date TEXT NOT NULL,
                category TEXT NOT NULL,
                activity TEXT NOT NULL,
                quantity REAL NOT NULL,
                unit TEXT NOT NULL,
                co2e_kg REAL NOT NULL,
                notes TEXT DEFAULT '',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_logs_date ON activity_logs(log_date)"
        )
        conn.commit()


def add_log(
    log_date: str | date,
    category: str,
    activity: str,
    quantity: float,
    notes: str = "",
    db_path: str = DB_PATH,
) -> int:
    """Insert a new activity log, automatically computing unit and kg CO2e."""
    meta = get_activity_meta(category, activity)
    co2e_kg = calculate_co2e(category, activity, quantity)
    date_str = log_date.isoformat() if isinstance(log_date, date) else str(log_date)

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO activity_logs (log_date, category, activity, quantity, unit, co2e_kg, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (date_str, category, activity, float(quantity), meta["unit"], co2e_kg, notes.strip()),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_all_logs(db_path: str = DB_PATH) -> pd.DataFrame:
    """Fetch all logs ordered chronologically as a clean DataFrame."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT id, log_date, category, activity, quantity, unit, co2e_kg, notes, created_at
            FROM activity_logs
            ORDER BY log_date ASC, id ASC
            """,
            conn,
        )
    if not df.empty:
        df["log_date"] = pd.to_datetime(df["log_date"]).dt.date
        df["co2e_kg"] = df["co2e_kg"].astype(float)
        df["quantity"] = df["quantity"].astype(float)
    return df


def delete_log(log_id: int, db_path: str = DB_PATH) -> None:
    """Delete a single log row by primary key."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM activity_logs WHERE id = ?", (int(log_id),))
        conn.commit()


def clear_all_logs(db_path: str = DB_PATH) -> None:
    """Remove all rows from activity_logs."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM activity_logs")
        conn.commit()


def count_logs(db_path: str = DB_PATH) -> int:
    """Return total number of stored activity rows."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM activity_logs").fetchone()
        return int(row["cnt"]) if row else 0


def seed_demo_data(
    force: bool = False,
    end_date: Optional[date] = None,
    db_path: str = DB_PATH,
) -> int:
    """Seed 30 days of realistic Indian urban daily habits + 2 abnormal spikes.

    Args:
        force: If True, clears existing logs and re-seeds fresh demo data.
        end_date: Final date of the 30-day series (defaults to today).
        db_path: SQLite database path.

    Returns:
        Number of rows inserted (0 if database already had data and force=False).
    """
    init_db(db_path)
    if not force and count_logs(db_path) > 0:
        return 0

    if force:
        clear_all_logs(db_path)

    rng = np.random.default_rng(seed=42)
    final_day = end_date or date.today()
    start_day = final_day - timedelta(days=29)

    rows_to_insert = []

    def _queue(d: date, category: str, activity: str, quantity: float, notes: str = "") -> None:
        meta = get_activity_meta(category, activity)
        co2e = calculate_co2e(category, activity, quantity)
        rows_to_insert.append(
            (d.isoformat(), category, activity, round(float(quantity), 2), meta["unit"], co2e, notes)
        )

    for offset in range(30):
        current_day = start_day + timedelta(days=offset)
        is_weekend = current_day.weekday() >= 5

        # 1. Baseline Home Electricity (CEA 0.71 kg/kWh) + Cooking LPG
        base_kwh = float(rng.uniform(2.8, 3.8))
        _queue(current_day, "Electricity", "Grid Electricity (CEA India Avg)", base_kwh, "Daily meter baseline")

        # Periodic AC usage (warm evenings / weekend afternoons)
        if offset % 2 == 0 or is_weekend:
            ac_hrs = float(rng.uniform(0.8, 1.5))
            _queue(current_day, "Electricity", "Home Air Conditioner (1.5T)", ac_hrs, "Evening cooling")

        if offset % 3 == 0:
            _queue(current_day, "Electricity", "LPG Cooking Gas", 0.35, "Home cooking allocation")

        # 2. Daily Commute (Metro / Two-wheeler / Auto / Weekend Cab)
        if not is_weekend:
            if offset % 4 == 0:
                _queue(current_day, "Transport", "Petrol Two-Wheeler", float(rng.uniform(12, 18)), "Office commute")
            else:
                _queue(current_day, "Transport", "Metro / Local Train", float(rng.uniform(14, 22)), "Daily metro commute")
                _queue(current_day, "Transport", "Auto Rickshaw (CNG)", float(rng.uniform(2.5, 4.5)), "Last-mile auto")
        else:
            _queue(current_day, "Transport", "Petrol Car / Cab", float(rng.uniform(8, 14)), "Weekend errands")

        # 3. Diet (Indian Vegetarian / Eggetarian / Chicken / Chai)
        _queue(current_day, "Food", "Vegetarian Thali / Meal", 1.0, "Home lunch")
        if offset % 3 == 1:
            _queue(current_day, "Food", "Chicken / Fish Meal", 1.0, "Dinner protein")
        else:
            _queue(current_day, "Food", "Eggetarian Meal" if offset % 2 == 0 else "Vegan Plant-Based Meal", 1.0, "Dinner")

        _queue(current_day, "Food", "Milk / Dairy Beverage", 2.0, "Morning & evening chai")

        if is_weekend and offset % 2 == 1:
            _queue(current_day, "Food", "Restaurant Food Delivery", 1.0, "Weekend food order")

        # 4. Periodic Shopping
        if offset in (3, 10, 18, 25):
            _queue(current_day, "Shopping", "Groceries & Household Essentials", 1.0, "Weekly household restock")
        if offset in (6, 20):
            _queue(current_day, "Shopping", "Online E-Commerce Parcel", 1.0, "Online order delivery")

        # --- Inject 2 Intentional Abnormal Emission Spikes ---
        # Spike 1 (Day offset 17 -> 12 days ago): Outstation Diesel SUV trip + AC + Mutton feast
        if offset == 17:
            _queue(
                current_day,
                "Transport",
                "Diesel Car / SUV",
                95.0,
                "Outstation highway trip (Spike 1)",
            )
            _queue(
                current_day,
                "Food",
                "Mutton / Red Meat Meal",
                1.0,
                "Celebration dinner",
            )

        # Spike 2 (Day offset 25 -> 4 days ago): Fast fashion haul + electronics + long cab ride
        if offset == 25:
            _queue(
                current_day,
                "Shopping",
                "Fast Fashion Apparel",
                2.0,
                "Festive wardrobe shopping (Spike 2)",
            )
            _queue(
                current_day,
                "Transport",
                "Petrol Car / Cab",
                42.0,
                "Cross-city cab travel",
            )

    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO activity_logs (log_date, category, activity, quantity, unit, co2e_kg, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        conn.commit()

    return len(rows_to_insert)
