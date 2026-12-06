"""Reusable preprocessing helpers for the Home Credit application data."""

from __future__ import annotations

import pandas as pd

DAYS_EMPLOYED_SENTINEL = 365243


def add_days_employed_anomaly_flag(frame: pd.DataFrame) -> pd.DataFrame:
    """Preserve the DAYS_EMPLOYED sentinel as a flag and mark its value missing.

    The Home Credit file uses 365243 as a special value in DAYS_EMPLOYED.
    Keeping an indicator avoids treating that value as a literal number of
    days. The transformation is applied to a copy and leaves the input intact.
    """
    result = frame.copy()
    if "DAYS_EMPLOYED" in result.columns:
        employed = pd.to_numeric(result["DAYS_EMPLOYED"], errors="coerce")
        result["DAYS_EMPLOYED_ANOMALY"] = employed.eq(DAYS_EMPLOYED_SENTINEL).astype("int8")
        result["DAYS_EMPLOYED"] = employed.mask(
            employed.eq(DAYS_EMPLOYED_SENTINEL)
        )
    return result
