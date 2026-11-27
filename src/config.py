"""Shared configuration, segment schemas, and Indian banking context."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

SEGMENTS = {
    "personal": {
        "label": "Personal Loans",
        "short_label": "Personal",
        "description": "Unsecured retail instalment loans; driven by FOIR, bureau score, employer stability, and recent EMI bounces.",
        "collateral": "Unsecured",
        "numeric_features": [
            "sanctioned_amount_inr",
            "interest_rate",
            "tenure_months",
            "loan_age_months",
            "emi_inr",
            "outstanding_balance_inr",
            "balance_to_sanctioned_ratio",
            "monthly_income_inr",
            "foir",
            "cibil_score",
            "dpd",
            "max_dpd_3m",
            "max_dpd_6m",
            "dpd_trend_3m",
            "bounced_emis_3m",
            "bounced_emis_6m",
            "employer_stability_yrs",
            "unsecured_enquiries_6m",
        ],
        "categorical_features": [
            "state",
            "branch_tier",
            "employment_type",
        ],
    },
    "vehicle": {
        "label": "Vehicle Loans",
        "short_label": "Vehicle",
        "description": "Two-wheeler, passenger car, and commercial vehicle loans; driven by depreciated LTV, vehicle usage type, FOIR, and bounce history.",
        "collateral": "Hypothecated Vehicle",
        "numeric_features": [
            "sanctioned_amount_inr",
            "interest_rate",
            "tenure_months",
            "loan_age_months",
            "emi_inr",
            "outstanding_balance_inr",
            "balance_to_sanctioned_ratio",
            "monthly_income_inr",
            "foir",
            "cibil_score",
            "dpd",
            "max_dpd_3m",
            "max_dpd_6m",
            "dpd_trend_3m",
            "bounced_emis_3m",
            "bounced_emis_6m",
            "ltv_origination_pct",
            "current_ltv_pct",
        ],
        "categorical_features": [
            "state",
            "branch_tier",
            "vehicle_category",
            "employment_type",
        ],
    },
    "home": {
        "label": "Home Loans",
        "short_label": "Home",
        "description": "Long-tenure residential mortgages; driven by floating-rate EMI resets, property LTV, FOIR stretch, and early payment slips.",
        "collateral": "Residential Property",
        "numeric_features": [
            "sanctioned_amount_inr",
            "interest_rate",
            "tenure_months",
            "loan_age_months",
            "emi_inr",
            "outstanding_balance_inr",
            "balance_to_sanctioned_ratio",
            "monthly_income_inr",
            "foir",
            "cibil_score",
            "dpd",
            "max_dpd_3m",
            "max_dpd_6m",
            "dpd_trend_3m",
            "bounced_emis_3m",
            "bounced_emis_6m",
            "ltv_origination_pct",
            "current_ltv_pct",
            "rate_hike_bps_cumulative",
        ],
        "categorical_features": [
            "state",
            "branch_tier",
            "property_type",
            "rate_type",
            "employment_type",
        ],
    },
}

# Indian states, representative branches, branch tiers, and macro stress factors
STATE_BRANCHES = {
    "Maharashtra": [
        ("Mumbai - Nariman Point", "Metro"),
        ("Pune - Shivajinagar", "Metro"),
        ("Nashik - College Road", "Urban"),
    ],
    "Karnataka": [
        ("Bengaluru - MG Road", "Metro"),
        ("Mysuru - Sayyaji Rao Rd", "Urban"),
    ],
    "Tamil Nadu": [
        ("Chennai - Anna Salai", "Metro"),
        ("Coimbatore - RS Puram", "Urban"),
    ],
    "Gujarat": [
        ("Ahmedabad - CG Road", "Metro"),
        ("Surat - Ring Road", "Urban"),
        ("Rajkot - Kalawad Road", "Semi-Urban"),
    ],
    "Uttar Pradesh": [
        ("Lucknow - Hazratganj", "Urban"),
        ("Kanpur - Mall Road", "Urban"),
        ("Varanasi - Sigra", "Semi-Urban"),
    ],
    "Rajasthan": [
        ("Jaipur - MI Road", "Urban"),
        ("Udaipur - Chetak Circle", "Semi-Urban"),
    ],
    "Telangana": [
        ("Hyderabad - Banjara Hills", "Metro"),
        ("Warangal - Hanamkonda", "Semi-Urban"),
    ],
    "West Bengal": [
        ("Kolkata - Park Street", "Metro"),
        ("Siliguri - Sevoke Road", "Semi-Urban"),
    ],
    "Delhi NCR": [
        ("New Delhi - Connaught Place", "Metro"),
        ("Gurugram - Cyber City", "Metro"),
    ],
    "Kerala": [
        ("Kochi - MG Road", "Urban"),
        ("Thrissur - Swaraj Round", "Semi-Urban"),
    ],
}

# Relative regional stress tilt used in synthetic generation (illustrative only)
STATE_STRESS_MODIFIER = {
    "Maharashtra": -0.08,
    "Karnataka": -0.10,
    "Tamil Nadu": -0.05,
    "Gujarat": 0.02,
    "Uttar Pradesh": 0.22,
    "Rajasthan": 0.16,
    "Telangana": 0.00,
    "West Bengal": 0.14,
    "Delhi NCR": 0.05,
    "Kerala": 0.08,
}

# Plain-language labels for feature groups in alert explanations
FEATURE_GROUP_LABELS = {
    "bounced_emis_3m": "Recent EMI bounces (3M)",
    "bounced_emis_6m": "EMI bounce history (6M)",
    "dpd": "Current days past due (DPD)",
    "max_dpd_3m": "Peak delinquency (3M)",
    "max_dpd_6m": "Peak delinquency (6M)",
    "dpd_trend_3m": "Worsening DPD trend (3M)",
    "foir": "High FOIR (EMI-to-income burden)",
    "cibil_score": "Credit bureau score (CIBIL-like)",
    "current_ltv_pct": "Elevated current LTV ratio",
    "ltv_origination_pct": "High origination LTV",
    "unsecured_enquiries_6m": "Recent unsecured credit enquiries",
    "employer_stability_yrs": "Short employment tenure",
    "rate_hike_bps_cumulative": "Floating-rate EMI reset burden",
    "interest_rate": "Higher loan interest rate",
    "balance_to_sanctioned_ratio": "High remaining principal share",
    "loan_age_months": "Loan seasoning / vintage stage",
    "state": "Regional portfolio risk factor",
    "branch_tier": "Branch tier risk profile",
    "employment_type": "Borrower occupation profile",
    "vehicle_category": "Vehicle collateral segment",
    "property_type": "Property collateral type",
    "rate_type": "Interest rate structure",
}

TRAIN_END_MONTH = "2025-11"
TEST_START_MONTH = "2025-12"
TEST_END_MONTH = "2026-03"
LATEST_SNAPSHOT_MONTH = "2026-06"

RISK_BAND_THRESHOLDS = {
    "High": 0.35,
    "Watch": 0.18,
}
