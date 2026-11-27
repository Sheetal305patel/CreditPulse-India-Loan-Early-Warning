"""Leakage-free feature engineering and early-stress labeling per loan segment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TEST_END_MONTH


def build_panel_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add trailing payment features and 3-month lookahead stress labels.

    All predictor features at month t use only information available on or before
    month t. Post-outcome columns (restructured_flag, write_off_flag) are never
    included in model inputs.
    """
    out = df.sort_values(["loan_id", "month"]).copy()
    grp = out.groupby("loan_id", sort=False)

    out["balance_to_sanctioned_ratio"] = np.round(
        out["outstanding_balance_inr"] / np.maximum(out["sanctioned_amount_inr"], 1.0), 4
    )

    out["max_dpd_3m"] = grp["dpd"].transform(lambda s: s.rolling(3, min_periods=1).max())
    out["max_dpd_6m"] = grp["dpd"].transform(lambda s: s.rolling(6, min_periods=1).max())
    lag3_dpd = grp["dpd"].shift(3).fillna(grp["dpd"].transform("first"))
    out["dpd_trend_3m"] = out["dpd"] - lag3_dpd

    out["bounced_emis_3m"] = grp["bounced_emi_flag"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    out["bounced_emis_6m"] = grp["bounced_emi_flag"].transform(lambda s: s.rolling(6, min_periods=1).sum())

    # Future 3-month window (t+1, t+2, t+3) strictly for target construction
    f1_dpd = grp["dpd"].shift(-1)
    f2_dpd = grp["dpd"].shift(-2)
    f3_dpd = grp["dpd"].shift(-3)
    future_max_dpd = pd.concat([f1_dpd, f2_dpd, f3_dpd], axis=1).max(axis=1, skipna=True)

    f1_b = grp["bounced_emi_flag"].shift(-1).fillna(0)
    f2_b = grp["bounced_emi_flag"].shift(-2).fillna(0)
    f3_b = grp["bounced_emi_flag"].shift(-3).fillna(0)
    future_bounces = f1_b + f2_b + f3_b

    has_full_window = out["month"] <= TEST_END_MONTH
    out["early_stress_next_3m"] = np.where(
        has_full_window & future_max_dpd.notna(),
        ((future_max_dpd >= 30) | (future_bounces >= 2)).astype(float),
        np.nan,
    )

    # Current DPD stage tag for dashboard filtering
    out["dpd_stage"] = np.where(
        out["dpd"] == 0,
        "0 DPD (Current)",
        np.where(out["dpd"] < 30, "1-29 DPD (Early Slip)", "30+ DPD (Delinquent)"),
    )
    return out
