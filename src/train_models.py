"""Train per-segment early-warning models using a strict time-based split,
evaluate out-of-time performance, and score the latest live monitoring month.
"""

from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    LATEST_SNAPSHOT_MONTH,
    MODELS_DIR,
    RISK_BAND_THRESHOLDS,
    SEGMENTS,
    TEST_END_MONTH,
    TEST_START_MONTH,
    TRAIN_END_MONTH,
)
from src.explainer import compute_healthy_baseline, explain_accounts
from src.features import build_panel_features


def _build_logreg_pipeline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=1000, C=0.8, random_state=42)),
    ])


def _build_hgb_pipeline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat_cols,
            ),
        ]
    )
    cat_indices = list(range(len(num_cols), len(num_cols) + len(cat_cols)))
    return Pipeline([
        ("pre", pre),
        (
            "clf",
            HistGradientBoostingClassifier(
                max_iter=180,
                max_depth=5,
                learning_rate=0.06,
                min_samples_leaf=30,
                l2_regularization=1.0,
                categorical_features=cat_indices,
                random_state=42,
            ),
        ),
    ])


def _eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, top_pct: float = 0.15) -> dict[str, float]:
    n = len(y_true)
    k = max(1, int(np.ceil(n * top_pct)))
    top_idx = np.argsort(-y_prob)[:k]
    flagged = np.zeros(n, dtype=int)
    flagged[top_idx] = 1

    positives = int(y_true.sum())
    negatives = int((1 - y_true).sum())
    tp = int(((flagged == 1) & (y_true == 1)).sum())
    fp = int(((flagged == 1) & (y_true == 0)).sum())

    recall_top = tp / positives if positives > 0 else 0.0
    false_alert_rate = fp / negatives if negatives > 0 else 0.0
    precision_top = tp / k

    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "recall_at_top15_pct": round(float(recall_top * 100.0), 2),
        "precision_at_top15_pct": round(float(precision_top * 100.0), 2),
        "false_alert_rate_at_top15_pct": round(float(false_alert_rate * 100.0), 2),
    }


def assign_risk_band(probs: np.ndarray) -> np.ndarray:
    return np.where(
        probs >= RISK_BAND_THRESHOLDS["High"],
        "High",
        np.where(probs >= RISK_BAND_THRESHOLDS["Watch"], "Watch", "Low"),
    )


def train_segment(segment: str) -> dict[str, object]:
    cfg = SEGMENTS[segment]
    raw_path = DATA_RAW_DIR / f"{segment}_loans.parquet"
    raw_df = pd.read_parquet(raw_path)

    panel = build_panel_features(raw_df)
    panel.to_parquet(DATA_PROCESSED_DIR / f"{segment}_panel.parquet", index=False)

    # Modeling population: active accounts currently < 30 DPD (true early-warning scope)
    model_df = panel[
        (panel["account_status"] == "Active")
        & (panel["dpd"] < 30)
        & (panel["month"] >= "2024-10")
        & (panel["early_stress_next_3m"].notna())
    ].copy()

    train_df = model_df[model_df["month"] <= TRAIN_END_MONTH].copy()
    test_df = model_df[(model_df["month"] >= TEST_START_MONTH) & (model_df["month"] <= TEST_END_MONTH)].copy()

    num_cols = cfg["numeric_features"]
    cat_cols = cfg["categorical_features"]
    feature_cols = num_cols + cat_cols

    X_train = train_df[feature_cols]
    y_train = train_df["early_stress_next_3m"].astype(int).to_numpy()
    X_test = test_df[feature_cols]
    y_test = test_df["early_stress_next_3m"].astype(int).to_numpy()

    logreg = _build_logreg_pipeline(num_cols, cat_cols)
    logreg.fit(X_train, y_train)
    p_log = logreg.predict_proba(X_test)[:, 1]

    hgb = _build_hgb_pipeline(num_cols, cat_cols)
    hgb.fit(X_train, y_train)
    p_hgb = hgb.predict_proba(X_test)[:, 1]

    m_log = _eval_metrics(y_test, p_log)
    m_hgb = _eval_metrics(y_test, p_hgb)

    # Pick champion by out-of-time PR-AUC
    champion_name = "HistGradientBoosting" if m_hgb["pr_auc"] >= m_log["pr_auc"] else "LogisticRegression"
    champion = hgb if champion_name == "HistGradientBoosting" else logreg

    joblib.dump(logreg, MODELS_DIR / f"{segment}_logreg.joblib")
    joblib.dump(hgb, MODELS_DIR / f"{segment}_hgb.joblib")

    baseline = compute_healthy_baseline(train_df, segment)
    with open(MODELS_DIR / f"{segment}_baseline.json", "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2)

    # Score latest live monitoring snapshot
    latest = panel[(panel["month"] == LATEST_SNAPSHOT_MONTH) & (panel["account_status"] == "Active")].copy()
    latest_probs = champion.predict_proba(latest[feature_cols])[:, 1]
    latest["risk_score"] = np.round(latest_probs, 4)
    latest["risk_score_pct"] = np.round(latest_probs * 100.0, 1)
    latest["risk_band"] = assign_risk_band(latest_probs)

    summaries, details_list = explain_accounts(champion, latest, segment, baseline, top_k=3)
    latest["alert_reasons"] = summaries
    latest["driver_details_json"] = [json.dumps(d) for d in details_list]
    latest["review_status"] = np.where(latest["risk_band"] == "Low", "Cleared", "Pending Review")

    latest = latest.sort_values(["risk_score", "outstanding_balance_inr"], ascending=[False, False]).reset_index(drop=True)
    latest.to_parquet(DATA_PROCESSED_DIR / f"{segment}_latest_scored.parquet", index=False)

    return {
        "segment": segment,
        "label": cfg["label"],
        "champion_model": champion_name,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_stress_rate_pct": round(float(y_train.mean() * 100.0), 2),
        "test_stress_rate_pct": round(float(y_test.mean() * 100.0), 2),
        "logistic_regression": m_log,
        "hist_gradient_boosting": m_hgb,
        "latest_active_accounts": int(len(latest)),
        "latest_high_risk_count": int((latest["risk_band"] == "High").sum()),
        "latest_watch_risk_count": int((latest["risk_band"] == "Watch").sum()),
    }


def main() -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics = {}
    for seg in SEGMENTS:
        print(f"Training & scoring segment: {seg}...")
        res = train_segment(seg)
        all_metrics[seg] = res
        print(
            f"  Champion={res['champion_model']} | "
            f"LogReg PR-AUC={res['logistic_regression']['pr_auc']:.3f} vs "
            f"HGB PR-AUC={res['hist_gradient_boosting']['pr_auc']:.3f} | "
            f"HGB Recall@Top15%={res['hist_gradient_boosting']['recall_at_top15_pct']:.1f}% | "
            f"High={res['latest_high_risk_count']}, Watch={res['latest_watch_risk_count']}"
        )

    with open(MODELS_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print("Saved models, metrics, and scored snapshots.")


if __name__ == "__main__":
    main()
