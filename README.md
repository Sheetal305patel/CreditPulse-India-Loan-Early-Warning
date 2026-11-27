# CreditPulse India — Retail Credit Early Warning & Stress Monitor

Most credit risk portfolio projects ask a single binary question at origination: *"Will this applicant default?"*  
In practice, a bank's retail risk team spends just as much time watching **existing, currently performing loans** — spotting subtle repayment slips before an account crosses 30+ or 90+ Days Past Due (DPD), figuring out which states or branches are heating up, and deciding which accounts a collections or relationship team should call first.

**CreditPulse India** is an interactive early-warning prototype built around that workflow for three separate Indian retail loan books: **Personal Loans**, **Vehicle Loans**, and **Home Loans**.

---

## Why Model Each Loan Segment Separately?

Combining unsecured personal loans, vehicle finance, and home mortgages into a single model blurs the signals that actually matter. In this project, each segment has its own simulated monthly panel, feature set, and trained models:

- **Personal Loans (Unsecured):** Driven heavily by monthly debt burden (**FOIR** — Fixed Obligation to Income Ratio), bureau score band, employer stability, recent unsecured credit enquiries, and early EMI bounces.
- **Vehicle Loans (Two-Wheeler, Passenger Car & Commercial):** Collateral depreciates over time, so **current Loan-to-Value (LTV)** moves dynamically alongside FOIR and vehicle usage type (commercial freight carries very different stress patterns from salaried passenger cars).
- **Home Loans (Long-Tenure Mortgages):** Much lower baseline delinquency than unsecured credit, but borrowers are sensitive to **floating-rate resets (`+bps`)**, property type (ready vs. under-construction), and FOIR stretch over 10–25 year tenures.

---

## How the Early-Warning Pipeline Works

1. **Simulated Monthly Panel + RBI Context (`src/generate_data.py`):**  
   Generates 24 monthly snapshots (`2024-07` to `2026-06`) across 4,500 accounts (1,500 per segment) spread across 10 Indian states and Metro / Urban / Semi-Urban branches. An illustrative RBI sector context table (`data/raw/rbi_macro_context.csv`) sits alongside the portfolio for macro framing.
2. **Leakage-Free Early Stress Definition (`src/features.py`):**  
   Models are trained **only on active accounts currently below 30 DPD** (`0–29 DPD`) — the accounts that have not yet slipped into formal delinquency. The target (`early_stress_next_3m`) asks whether a loan crosses **30+ DPD** or records **2+ bounced EMIs** over the next three months (`t+1` to `t+3`). Post-event fields like `restructured_flag` and `write_off_flag` are strictly kept out of model inputs.
3. **Time-Based Split (`src/train_models.py`):**  
   Instead of a random row split across time, models train on `2024-10` through `2025-11` and are evaluated out-of-time on `2025-12` through `2026-03`, comparing a **Logistic Regression** baseline against **HistGradientBoosting**.
4. **Plain-Language Explanations (`src/explainer.py`):**  
   Every flagged account gets human-readable alert reasons measured in percentage-point (`+pp`) impact relative to a healthy (`0 DPD`) segment median borrower — for example, *"2 bounced EMI(s) in last 3M (+18.4pp)"* or *"High FOIR (62% of income)"*.

### Out-of-Time Validation Snapshot (`2025-12` to `2026-03`)

Because early-warning events among `0–29 DPD` accounts are relatively rare (`1.6%` to `3.4%` across segments), plain accuracy is misleading. We track **PR-AUC**, **ROC-AUC**, and **Recall @ Top 15% Flagged** (how many future stressed accounts you catch if your team reviews the riskiest 15% each month):

| Segment | Observed 3M Stress Rate | Champion Model | Out-of-Time PR-AUC | ROC-AUC | Recall @ Top 15% Flagged |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Personal Loans** | 3.44% | Logistic Regression | 0.294 | 0.738 | 54.1% *(HGB: 55.3%)* |
| **Vehicle Loans** | 3.16% | HistGradientBoosting | 0.266 | 0.760 | 55.0% |
| **Home Loans** | 1.61% | HistGradientBoosting | 0.249 | 0.741 | 57.0% |

---

## Inside the Dashboard (`app.py`)

You can start in the **Executive Bank Overview** to compare all three books side by side, or switch into **Personal Loans**, **Vehicle Loans**, or **Home Loans** in the sidebar:

- **Portfolio Overview:** Active AUM (₹ Cr), overdue balance (`1+ DPD`), watchlist share, 24-month trajectory switcher (`Early Slip vs. 30+ DPD`, `EMI Bounce Rate`, `Avg DPD`), and risk band distribution.
- **Risk Hotspots:** Interactive **State × Branch Tier** risk heatmap, top branches, origination vintage cohorts, and segment-specific breakdowns (employment type, vehicle category, property type, FOIR bands).
- **Review Queue:** Prioritized analyst queue with 6-month DPD trails, plain-language alert reasons, live status tracking (`Pending Review`, `Customer Contacted`, `Restructure Watch`, `Cleared`), keyword filtering, and CSV export.
- **Loan Detail & What-If Cure Simulator:** Inspect any borrower's 12-month DPD/balance history, `+pp` driver chart, and test live what-if actions (e.g., EMI relief or curing DPD back to `0`) against the trained model.
- **Stress Scenario:** Run 1-click macro presets (e.g., *RBI Rate Tightening +150 bps*, *Severe Income & Regional Shock*) or custom sliders to see a **Baseline vs. Stressed** risk-band migration matrix.

---

## Running Locally

```bash
git clone https://github.com/Sheetal305patel/CreditPulse-India-Loan-Early-Warning.git
cd CreditPulse-India-Loan-Early-Warning
pip install -r requirements.txt
streamlit run app.py
```

If you want to regenerate the synthetic panels and retrain the segment models from scratch:

```bash
python -m src.generate_data
python -m src.train_models
streamlit run app.py
```

---

## Project Structure

```text
├── .streamlit/config.toml    # Light banking theme & Streamlit config
├── data/
│   ├── raw/                  # Synthetic segment panels + illustrative RBI context CSV
│   └── processed/            # Feature-engineered panels & scored latest snapshots
├── models/                   # Per-segment Logistic Regression & HGB models + metrics JSON
├── src/
│   ├── config.py             # Segment schemas, Indian states/branches, cutoffs
│   ├── generate_data.py      # Synthetic monthly loan panel simulator
│   ├── features.py           # Rolling delinquency features & 3M lookahead label
│   ├── explainer.py          # Plain-language baseline-contrastive risk drivers
│   ├── train_models.py       # Time-split training, evaluation, and snapshot scoring
│   ├── stress_test.py        # Hypothetical macro/regional scenario engine
│   └── ui_helpers.py         # Indian INR (Cr / L) formatting & Altair charts
├── app.py                    # Multi-segment Streamlit application
└── requirements.txt
```

---

## Limitations & Important Disclaimers

- **Synthetic Account Data:** Real account-level Indian bank histories are private. All borrower and payment records in this repository are **synthetically generated** for demonstration and do not represent real bank customers.
- **Decision Support Only:** Scores are designed to help prioritize human analyst review — they are **not** an automated credit approval/rejection system.
- **Not Regulatory Classification:** Delinquency buckets shown here reflect the prototype's dataset definitions and do **not** establish formal regulatory **SMA** or **NPA** classification under RBI Prudential Norms.
