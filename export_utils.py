"""Helpers for preparing activity log exports."""

from datetime import date

import pandas as pd


def filter_logs_by_date_range(
    logs: pd.DataFrame,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Return a copy of logs whose dates fall within the inclusive range."""
    if start_date > end_date:
        raise ValueError("Start date must be on or before end date.")
    if logs.empty:
        return logs.copy()

    log_dates = pd.to_datetime(logs["log_date"], errors="raise").dt.date
    in_range = (log_dates >= start_date) & (log_dates <= end_date)
    return logs.loc[in_range].copy()
