"""Hypothetical stress-testing scenario engine for Indian loan segments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import RISK_BAND_THRESHOLDS, SEGMENTS


def _recompute_emi(principal: np.ndarray, annual_rate_pct: np.ndarray, tenure_months: np.ndarray) -> np.ndarray:
    r = (annual_rate_pct / 100.0) / 12.0
    factor = (1.0 + r) ** tenure_months
    return principal * r * factor / np.maximum(factor - 1.0, 1e-6)


def apply_stress_scenario(
    df_latest: pd.DataFrame,
    model,
    segment: str,
    income_shock_pct: float = 0.0,
    rate_shock_bps: int = 0,
    collateral_haircut_pct: float = 0.0,
    target_state: str = "All States",
    regional_dpd_bump: int = 0,
) -> pd.DataFrame:
    """Apply hypothetical macro/regional shocks to latest active accounts and re-score.

    Clearly labeled as hypothetical sensitivity analysis — not a forecast or regulatory
    stress test.
    """
    cfg = SEGMENTS[segment]
    feature_cols = cfg["numeric_features"] + cfg["categorical_features"]
    stressed = df_latest.copy()

    # 1. Income shock reduces monthly income -> increases FOIR
    if income_shock_pct != 0.0:
        stressed["monthly_income_inr"] = np.maximum(
            stressed["monthly_income_inr"] * (1.0 + income_shock_pct / 100.0), 5000.0
        )

    # 2. Interest rate shock (applies to floating-rate home loans, and new/reset burden in scenario)
    if rate_shock_bps != 0:
        if segment == "home" and "rate_type" in stressed.columns:
            is_float = stressed["rate_type"] == "Floating"
            stressed.loc[is_float, "interest_rate"] = stressed.loc[is_float, "interest_rate"] + (rate_shock_bps / 100.0)
            stressed.loc[is_float, "rate_hike_bps_cumulative"] = (
                stressed.loc[is_float, "rate_hike_bps_cumulative"] + rate_shock_bps
            )
        else:
            stressed["interest_rate"] = stressed["interest_rate"] + (rate_shock_bps / 100.0)

        stressed["emi_inr"] = _recompute_emi(
            stressed["sanctioned_amount_inr"].to_numpy(),
            stressed["interest_rate"].to_numpy(),
            stressed["tenure_months"].to_numpy(),
        )

    stressed["foir"] = np.clip(
        (stressed["emi_inr"] + stressed["existing_emi_inr"]) / np.maximum(stressed["monthly_income_inr"], 5000.0),
        0.08,
        0.95,
    )

    # 3. Collateral valuation haircut -> higher current LTV for secured loans
    if collateral_haircut_pct != 0.0 and "current_ltv_pct" in stressed.columns:
        valid_ltv = stressed["current_ltv_pct"].notna()
        haircut_factor = max(0.3, 1.0 - collateral_haircut_pct / 100.0)
        stressed.loc[valid_ltv, "current_ltv_pct"] = np.clip(
            stressed.loc[valid_ltv, "current_ltv_pct"] / haircut_factor, 5.0, 160.0
        )

    # 4. Regional delinquency shock
    if regional_dpd_bump > 0:
        if target_state == "All States":
            mask = np.ones(len(stressed), dtype=bool)
        else:
            mask = (stressed["state"] == target_state).to_numpy()
        stressed.loc[mask, "dpd"] = np.minimum(180, stressed.loc[mask, "dpd"] + regional_dpd_bump)
        stressed.loc[mask, "max_dpd_3m"] = np.maximum(stressed.loc[mask, "max_dpd_3m"], stressed.loc[mask, "dpd"])
        stressed.loc[mask, "max_dpd_6m"] = np.maximum(stressed.loc[mask, "max_dpd_6m"], stressed.loc[mask, "dpd"])
        stressed.loc[mask, "dpd_trend_3m"] = stressed.loc[mask, "dpd_trend_3m"] + regional_dpd_bump

    probs = model.predict_proba(stressed[feature_cols])[:, 1]
    stressed["stressed_risk_score"] = np.round(probs, 4)
    stressed["stressed_risk_score_pct"] = np.round(probs * 100.0, 1)
    stressed["stressed_risk_band"] = np.where(
        probs >= RISK_BAND_THRESHOLDS["High"],
        "High",
        np.where(probs >= RISK_BAND_THRESHOLDS["Watch"], "Watch", "Low"),
    )
    return stressed
