"""Plain-language per-account alert explanations via baseline-contrastive risk attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_GROUP_LABELS, SEGMENTS


def compute_healthy_baseline(df_train: pd.DataFrame, segment: str) -> dict[str, object]:
    """Compute healthy (0 DPD, non-stress) median/mode reference values for a segment."""
    seg_cfg = SEGMENTS[segment]
    healthy = df_train[(df_train["dpd"] == 0) & (df_train["early_stress_next_3m"] == 0)]
    if len(healthy) < 50:
        healthy = df_train[df_train["dpd"] == 0]

    baseline: dict[str, object] = {}
    for col in seg_cfg["numeric_features"]:
        baseline[col] = float(healthy[col].median())
    for col in seg_cfg["categorical_features"]:
        baseline[col] = str(healthy[col].mode().iloc[0])
    return baseline


def _format_driver_phrase(feature: str, value: object) -> str:
    if feature == "bounced_emis_3m":
        return f"{int(round(float(value)))} bounced EMI(s) in last 3M"
    if feature == "bounced_emis_6m":
        return f"{int(round(float(value)))} bounced EMI(s) in last 6M"
    if feature == "dpd":
        return f"Currently {int(round(float(value)))} DPD"
    if feature == "max_dpd_3m":
        return f"Peak {int(round(float(value)))} DPD in last 3M"
    if feature == "max_dpd_6m":
        return f"Peak {int(round(float(value)))} DPD in last 6M"
    if feature == "dpd_trend_3m":
        v = int(round(float(value)))
        return f"DPD worsened by +{v} days over 3M" if v > 0 else f"DPD trend ({v:+d}d)"
    if feature == "foir":
        return f"High FOIR ({float(value) * 100:.0f}% of income)"
    if feature == "cibil_score":
        return f"Lower bureau score ({int(round(float(value)))})"
    if feature == "current_ltv_pct":
        return f"Elevated current LTV ({float(value):.0f}%)"
    if feature == "ltv_origination_pct":
        return f"High origination LTV ({float(value):.0f}%)"
    if feature == "unsecured_enquiries_6m":
        return f"{int(round(float(value)))} unsecured credit enquiries (6M)"
    if feature == "employer_stability_yrs":
        return f"Short job tenure ({float(value):.1f} yrs)"
    if feature == "rate_hike_bps_cumulative":
        return f"Floating rate reset (+{int(round(float(value)))} bps)"
    if feature == "interest_rate":
        return f"Elevated rate ({float(value):.1f}%)"
    if feature == "balance_to_sanctioned_ratio":
        return f"High balance remaining ({float(value) * 100:.0f}%)"
    if feature == "loan_age_months":
        return f"Loan age {int(round(float(value)))} months"
    if feature == "tenure_months":
        return f"Loan tenure {int(round(float(value)))} months"
    if feature == "sanctioned_amount_inr":
        return f"Sanctioned amount ₹{float(value) / 1e5:.1f} L"
    if feature == "outstanding_balance_inr":
        return f"Outstanding balance ₹{float(value) / 1e5:.1f} L"
    if feature == "emi_inr":
        return f"Monthly EMI ₹{int(round(float(value))):,}"
    if feature == "monthly_income_inr":
        return f"Monthly income ₹{int(round(float(value))):,}"
    if feature in ("state", "branch_tier", "employment_type", "vehicle_category", "property_type", "rate_type"):
        return f"{FEATURE_GROUP_LABELS.get(feature, feature)}: {value}"
    return f"{FEATURE_GROUP_LABELS.get(feature, feature)}: {value}"


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p_clip / (1.0 - p_clip))


def explain_accounts(
    model,
    df_rows: pd.DataFrame,
    segment: str,
    baseline: dict[str, object],
    top_k: int = 3,
) -> tuple[list[str], list[list[dict[str, object]]]]:
    """Estimate probability-point (+pp) risk drivers for each account vs. healthy baseline.

    Uses probability-point delta for magnitude and log-odds delta for tie-breaking
    when probabilities saturate near 100%.
    """
    seg_cfg = SEGMENTS[segment]
    features = seg_cfg["numeric_features"] + seg_cfg["categorical_features"]
    if df_rows.empty:
        return [], []

    work = df_rows[features].copy()
    p_base = model.predict_proba(work)[:, 1]
    l_base = _logit(p_base)

    deltas = np.zeros((len(work), len(features)), dtype=float)
    logit_deltas = np.zeros((len(work), len(features)), dtype=float)
    for j, col in enumerate(features):
        modified = work.copy()
        modified[col] = baseline[col]
        p_mod = model.predict_proba(modified)[:, 1]
        deltas[:, j] = (p_base - p_mod) * 100.0
        logit_deltas[:, j] = l_base - _logit(p_mod)

    summaries: list[str] = []
    details_list: list[list[dict[str, object]]] = []

    for i in range(len(work)):
        row_deltas = deltas[i]
        row_logits = logit_deltas[i]
        # Rank primarily by probability delta, breaking saturation ties with log-odds delta
        order = sorted(
            range(len(features)),
            key=lambda j: (round(float(row_deltas[j]), 2), float(row_logits[j])),
            reverse=True,
        )
        drivers = []
        for j in order:
            col = features[j]
            impact_pp = float(row_deltas[j])
            val = work.iloc[i][col]
            if hasattr(val, "item"):
                val = val.item()
            drivers.append({
                "feature": col,
                "label": FEATURE_GROUP_LABELS.get(col, col),
                "phrase": _format_driver_phrase(col, val),
                "impact_pp": round(impact_pp, 2),
                "value": val,
            })

        positive_drivers = [d for d in drivers if d["impact_pp"] > 0.3]
        top_drivers = positive_drivers[:top_k] if positive_drivers else drivers[:top_k]
        summary = " | ".join(
            f"{d['phrase']} (+{d['impact_pp']:.1f}pp)" if d["impact_pp"] > 0.05 else d["phrase"]
            for d in top_drivers
        )
        summaries.append(summary)
        details_list.append(drivers[:8])

    return summaries, details_list
