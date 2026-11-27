"""Generate synthetic Indian bank monthly loan-panel datasets for three loan segments
(Personal Loans, Vehicle Loans, Home Loans) plus illustrative RBI macro context.

IMPORTANT DISCLAIMER:
All account-level records created by this script are 100% SYNTHETIC prototype data
for demonstrating early-warning analytics. They do not represent real bank accounts
or regulatory SMA/NPA classifications.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA_RAW_DIR, STATE_BRANCHES, STATE_STRESS_MODIFIER


def _calc_emi(principal: np.ndarray, annual_rate_pct: np.ndarray, tenure_months: np.ndarray) -> np.ndarray:
    r = (annual_rate_pct / 100.0) / 12.0
    factor = (1.0 + r) ** tenure_months
    return principal * r * factor / np.maximum(factor - 1.0, 1e-6)


def _remaining_balance(
    principal: np.ndarray,
    annual_rate_pct: np.ndarray,
    tenure_months: np.ndarray,
    age_months: np.ndarray,
) -> np.ndarray:
    r = (annual_rate_pct / 100.0) / 12.0
    n = tenure_months
    k = np.clip(age_months, 0, n)
    denom = np.maximum((1.0 + r) ** n - 1.0, 1e-6)
    bal = principal * (((1.0 + r) ** n - (1.0 + r) ** k) / denom)
    return np.maximum(bal, 0.0)


def _month_list(start: str = "2024-07", periods: int = 24) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start=start, periods=periods, freq="M")]


def _pick_geography(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    states = list(STATE_BRANCHES.keys())
    state_weights = np.array([0.18, 0.12, 0.11, 0.10, 0.13, 0.07, 0.08, 0.08, 0.08, 0.05])
    chosen_states = rng.choice(states, size=n, p=state_weights)

    branches = np.empty(n, dtype=object)
    tiers = np.empty(n, dtype=object)
    for i, st in enumerate(chosen_states):
        opts = STATE_BRANCHES[st]
        idx = int(rng.integers(0, len(opts)))
        branches[i], tiers[i] = opts[idx]
    return chosen_states, branches, tiers


def _simulate_panel(
    rng: np.random.Generator,
    segment: str,
    accounts: pd.DataFrame,
    months: list[str],
    base_stress_hazard: float,
) -> pd.DataFrame:
    """Simulate realistic monthly payment & early-warning dynamics for each account."""
    n_acc = len(accounts)
    n_m = len(months)
    month_periods = pd.PeriodIndex(months, freq="M")
    orig_periods = pd.PeriodIndex(accounts["origination_month"], freq="M")

    # Latent baseline risk score per account (higher => more vulnerable to income/cashflow shocks)
    cibil_risk = (750.0 - accounts["cibil_score"].to_numpy()) / 120.0
    foir_risk = (accounts["foir_base"].to_numpy() - 0.35) * 2.4
    state_risk = np.array([STATE_STRESS_MODIFIER[s] for s in accounts["state"]])
    tier_risk = np.where(accounts["branch_tier"] == "Semi-Urban", 0.14, np.where(accounts["branch_tier"] == "Urban", 0.05, -0.04))

    seg_risk = np.zeros(n_acc)
    if segment == "personal":
        emp_risk = np.where(accounts["employment_type"] == "Self-Employed", 0.25,
                            np.where(accounts["employment_type"] == "Salaried Private", 0.08, -0.18))
        enq_risk = (accounts["unsecured_enquiries_6m"].to_numpy() - 1.5) * 0.12
        ten_risk = np.where(accounts["employer_stability_yrs"].to_numpy() < 2.0, 0.18, -0.05)
        seg_risk = emp_risk + enq_risk + ten_risk
    elif segment == "vehicle":
        veh_risk = np.where(accounts["vehicle_category"] == "Commercial Vehicle", 0.32,
                            np.where(accounts["vehicle_category"] == "Two-Wheeler", 0.16, -0.10))
        ltv_risk = (accounts["ltv_origination_pct"].to_numpy() - 75.0) / 35.0
        seg_risk = veh_risk + ltv_risk
    elif segment == "home":
        prop_risk = np.where(accounts["property_type"] == "Under-Construction", 0.22,
                             np.where(accounts["property_type"] == "Independent House", 0.06, -0.08))
        ltv_risk = (accounts["ltv_origination_pct"].to_numpy() - 72.0) / 40.0
        rate_risk = np.where(accounts["rate_type"] == "Floating", 0.12, -0.10)
        seg_risk = prop_risk + ltv_risk + rate_risk

    latent_vulnerability = base_stress_hazard + 0.55 * cibil_risk + 0.65 * foir_risk + 0.45 * state_risk + tier_risk + seg_risk

    # Assign a hidden shock onset month for a subset of accounts (models real macro/personal stress events)
    # Probability of entering a stress episode across the 24-month window
    p_episode = 1.0 / (1.0 + np.exp(-(latent_vulnerability - 1.65)))
    has_episode = rng.random(n_acc) < p_episode
    episode_start_idx = rng.integers(2, n_m, size=n_acc)
    # Half of episodes resolve after 3-5 months (temporary stress), half escalate
    episode_escalates = rng.random(n_acc) < np.clip(0.35 + 0.25 * cibil_risk + 0.20 * foir_risk, 0.20, 0.85)

    # Macro cycle wave (mild seasonal tightening in Q4 FY / post-monsoon or repo reset)
    macro_wave = np.array([0.0, 0.02, 0.04, 0.06, 0.04, 0.01, -0.02, -0.03,
                           0.00, 0.03, 0.05, 0.07, 0.05, 0.02, 0.00, 0.02,
                           0.04, 0.06, 0.08, 0.07, 0.05, 0.04, 0.03, 0.04])

    rows = []
    # Track running state per account
    dpd = np.zeros(n_acc, dtype=int)
    income_mult = np.ones(n_acc, dtype=float)
    rate_hike_bps = np.zeros(n_acc, dtype=float)
    active = np.ones(n_acc, dtype=bool)
    write_off = np.zeros(n_acc, dtype=bool)
    restructured = np.zeros(n_acc, dtype=bool)

    for m_idx, m_str in enumerate(months):
        m_period = month_periods[m_idx]
        started = orig_periods <= m_period
        age_months = np.maximum((m_period.year - orig_periods.year) * 12 + (m_period.month - orig_periods.month), 0)

        # Floating rate hike simulation for home loans (cumulative bps resets)
        if segment == "home":
            is_floating = (accounts["rate_type"] == "Floating").to_numpy()
            if m_idx in (4, 9, 15, 19):
                bps_bump = rng.choice([0.0, 25.0, 50.0], size=n_acc, p=[0.25, 0.55, 0.20])
                rate_hike_bps = np.where(started & is_floating, rate_hike_bps + bps_bump, rate_hike_bps)

        effective_rate = accounts["interest_rate"].to_numpy() + rate_hike_bps / 100.0
        emi_now = _calc_emi(
            accounts["sanctioned_amount_inr"].to_numpy(),
            effective_rate,
            accounts["tenure_months"].to_numpy(),
        )
        bal_now = _remaining_balance(
            accounts["sanctioned_amount_inr"].to_numpy(),
            effective_rate,
            accounts["tenure_months"].to_numpy(),
            age_months,
        )
        # Paid off loans become inactive
        paid_off = (age_months >= accounts["tenure_months"].to_numpy()) | (bal_now < 500.0)

        # Income drift / shock during stress episode
        in_episode = started & active & (~paid_off) & has_episode & (m_idx >= episode_start_idx)
        months_in_ep = np.where(in_episode, m_idx - episode_start_idx, -1)

        # Income dips slightly when entering episode
        just_started_ep = months_in_ep == 0
        income_mult = np.where(just_started_ep, rng.uniform(0.76, 0.94, size=n_acc), income_mult)
        # Recover if non-escalating after 4 months
        recovered_ep = in_episode & (~episode_escalates) & (months_in_ep >= 4)
        income_mult = np.where(recovered_ep, np.minimum(1.0, income_mult + 0.06), income_mult)

        monthly_income_now = accounts["monthly_income_inr"].to_numpy() * income_mult
        foir_now = np.clip((emi_now + accounts["existing_emi_inr"].to_numpy()) / np.maximum(monthly_income_now, 5000.0), 0.08, 0.95)

        # Early-warning precursor stage: months 0 and 1 of episode have high EMI bounce & mild DPD (5-25)
        # Escalating episodes push into 30+ DPD in months 2+
        bounced = np.zeros(n_acc, dtype=int)
        new_dpd = np.zeros(n_acc, dtype=int)

        # Background noise bounce/late fee for non-episode accounts
        noise_p = np.clip(0.015 + 0.012 * np.maximum(cibil_risk, 0) + macro_wave[m_idx] * 0.25, 0.005, 0.07)
        noise_hit = started & active & (~paid_off) & (~in_episode) & (rng.random(n_acc) < noise_p)

        # Mild stress during episode month 0-1 (pre-30+ DPD warning!)
        early_ep = in_episode & (months_in_ep <= 1)
        escalating_ep = in_episode & episode_escalates & (months_in_ep >= 2)
        non_esc_ep = in_episode & (~episode_escalates) & (months_in_ep >= 2) & (months_in_ep < 4)

        for i in np.where(started & active & (~paid_off))[0]:
            if escalating_ep[i]:
                # Progressing toward 30+, 60+, 90+ DPD
                bounced[i] = int(rng.random() < 0.78)
                if dpd[i] == 0:
                    new_dpd[i] = int(rng.integers(15, 32))
                else:
                    new_dpd[i] = min(180, dpd[i] + int(rng.integers(18, 32)))
            elif early_ep[i]:
                # Early warning precursor phase! Bounce + mild slip (mostly < 30 DPD)
                bounced[i] = int(rng.random() < 0.72)
                if bounced[i] == 1:
                    new_dpd[i] = int(rng.integers(6, 26))
                else:
                    new_dpd[i] = int(rng.integers(0, 12))
            elif non_esc_ep[i]:
                bounced[i] = int(rng.random() < 0.35)
                new_dpd[i] = int(rng.integers(0, 22)) if bounced[i] else max(0, dpd[i] - 10)
            elif recovered_ep[i]:
                bounced[i] = 0
                new_dpd[i] = max(0, dpd[i] - 15)
            elif noise_hit[i]:
                bounced[i] = 1
                new_dpd[i] = int(rng.integers(1, 14))
            else:
                bounced[i] = 0
                new_dpd[i] = max(0, dpd[i] - 15)

        dpd = new_dpd

        # Restructuring / write-off only happens AFTER deep DPD (never used as input feature)
        write_off = write_off | (started & active & (dpd >= 120) & (rng.random(n_acc) < 0.35))
        restructured = restructured | (started & active & (dpd >= 60) & (~write_off) & (rng.random(n_acc) < 0.12))

        # Collateral depreciation for vehicle & modest appreciation/stability for home
        if segment == "vehicle":
            dep_factor = np.maximum(0.35, 1.0 - 0.011 * age_months)
            coll_val_now = accounts["collateral_value_orig_inr"].to_numpy() * dep_factor
            curr_ltv = np.clip((bal_now / np.maximum(coll_val_now, 1.0)) * 100.0, 5.0, 145.0)
        elif segment == "home":
            app_factor = 1.0 + 0.0035 * age_months
            coll_val_now = accounts["collateral_value_orig_inr"].to_numpy() * app_factor
            curr_ltv = np.clip((bal_now / np.maximum(coll_val_now, 1.0)) * 100.0, 5.0, 105.0)
        else:
            coll_val_now = np.zeros(n_acc)
            curr_ltv = np.full(n_acc, np.nan)

        status_arr = np.where(write_off, "Written Off", np.where(paid_off, "Closed", "Active"))

        mask = started
        df_m = pd.DataFrame({
            "loan_id": accounts["loan_id"].to_numpy()[mask],
            "segment": segment,
            "month": m_str,
            "origination_month": accounts["origination_month"].to_numpy()[mask],
            "origination_quarter": accounts["origination_quarter"].to_numpy()[mask],
            "state": accounts["state"].to_numpy()[mask],
            "branch": accounts["branch"].to_numpy()[mask],
            "branch_tier": accounts["branch_tier"].to_numpy()[mask],
            "sanctioned_amount_inr": np.round(accounts["sanctioned_amount_inr"].to_numpy()[mask], 0),
            "interest_rate": np.round(effective_rate[mask], 2),
            "tenure_months": accounts["tenure_months"].to_numpy()[mask],
            "loan_age_months": age_months[mask],
            "emi_inr": np.round(emi_now[mask], 0),
            "outstanding_balance_inr": np.round(np.where(write_off[mask], 0.0, bal_now[mask]), 0),
            "monthly_income_inr": np.round(monthly_income_now[mask], 0),
            "existing_emi_inr": np.round(accounts["existing_emi_inr"].to_numpy()[mask], 0),
            "foir": np.round(foir_now[mask], 4),
            "cibil_score": accounts["cibil_score"].to_numpy()[mask],
            "employment_type": accounts["employment_type"].to_numpy()[mask],
            "collateral_type": accounts["collateral_type"].to_numpy()[mask],
            "collateral_value_inr": np.round(coll_val_now[mask], 0),
            "ltv_origination_pct": np.round(accounts["ltv_origination_pct"].to_numpy()[mask], 1),
            "current_ltv_pct": np.round(curr_ltv[mask], 1),
            "dpd": dpd[mask],
            "bounced_emi_flag": bounced[mask],
            "restructured_flag": restructured[mask].astype(int),
            "write_off_flag": write_off[mask].astype(int),
            "account_status": status_arr[mask],
        })

        # Segment-specific fields
        if segment == "personal":
            df_m["employer_stability_yrs"] = accounts["employer_stability_yrs"].to_numpy()[mask]
            df_m["unsecured_enquiries_6m"] = accounts["unsecured_enquiries_6m"].to_numpy()[mask]
        elif segment == "vehicle":
            df_m["vehicle_category"] = accounts["vehicle_category"].to_numpy()[mask]
        elif segment == "home":
            df_m["property_type"] = accounts["property_type"].to_numpy()[mask]
            df_m["rate_type"] = accounts["rate_type"].to_numpy()[mask]
            df_m["rate_hike_bps_cumulative"] = rate_hike_bps[mask]

        rows.append(df_m)
        active = active & (~write_off) & (~paid_off)

    panel = pd.concat(rows, ignore_index=True)
    panel = panel.sort_values(["loan_id", "month"]).reset_index(drop=True)
    return panel


def generate_personal_loans(rng: np.random.Generator, n: int = 1500) -> pd.DataFrame:
    states, branches, tiers = _pick_geography(rng, n)
    orig_months = rng.choice(_month_list("2023-10", 24), size=n)
    orig_q = pd.PeriodIndex(orig_months, freq="M").asfreq("Q").astype(str)

    emp_type = rng.choice(["Salaried PSU", "Salaried Private", "Self-Employed"], size=n, p=[0.20, 0.55, 0.25])
    income = np.where(emp_type == "Self-Employed", rng.lognormal(11.1, 0.45, n), rng.lognormal(11.0, 0.40, n))
    income = np.clip(income, 22000, 350000)

    sanctioned = np.clip(rng.lognormal(12.7, 0.55, n), 75000, 2000000)
    sanctioned = np.round(sanctioned / 5000) * 5000
    tenure = rng.choice([12, 24, 36, 48, 60], size=n, p=[0.08, 0.22, 0.35, 0.20, 0.15])
    cibil = np.clip(rng.normal(725, 52, n).astype(int), 560, 860)
    rate = np.clip(16.5 - (cibil - 650) * 0.025 + rng.normal(0, 0.8, n), 10.5, 19.5)

    emi = _calc_emi(sanctioned, rate, tenure)
    existing_emi = income * rng.uniform(0.05, 0.28, size=n)
    foir_base = np.clip((emi + existing_emi) / income, 0.12, 0.82)

    accounts = pd.DataFrame({
        "loan_id": [f"PL-{100000 + i}" for i in range(n)],
        "origination_month": orig_months,
        "origination_quarter": orig_q,
        "state": states,
        "branch": branches,
        "branch_tier": tiers,
        "sanctioned_amount_inr": sanctioned,
        "interest_rate": rate,
        "tenure_months": tenure,
        "monthly_income_inr": income,
        "existing_emi_inr": existing_emi,
        "foir_base": foir_base,
        "cibil_score": cibil,
        "employment_type": emp_type,
        "collateral_type": "Unsecured",
        "collateral_value_orig_inr": np.zeros(n),
        "ltv_origination_pct": np.full(n, np.nan),
        "employer_stability_yrs": np.round(np.clip(rng.exponential(3.8, n), 0.3, 20.0), 1),
        "unsecured_enquiries_6m": rng.poisson(1.6, size=n),
    })
    return _simulate_panel(rng, "personal", accounts, _month_list("2024-07", 24), base_stress_hazard=0.25)


def generate_vehicle_loans(rng: np.random.Generator, n: int = 1500) -> pd.DataFrame:
    states, branches, tiers = _pick_geography(rng, n)
    orig_months = rng.choice(_month_list("2023-10", 24), size=n)
    orig_q = pd.PeriodIndex(orig_months, freq="M").asfreq("Q").astype(str)

    veh_cat = rng.choice(["Two-Wheeler", "Passenger Car", "Commercial Vehicle"], size=n, p=[0.30, 0.50, 0.20])
    emp_type = rng.choice(["Salaried PSU", "Salaried Private", "Self-Employed"], size=n, p=[0.15, 0.45, 0.40])

    coll_val = np.where(
        veh_cat == "Two-Wheeler", rng.uniform(75000, 180000, n),
        np.where(veh_cat == "Passenger Car", rng.uniform(550000, 1800000, n), rng.uniform(900000, 3200000, n))
    )
    ltv_orig = np.where(veh_cat == "Two-Wheeler", rng.uniform(70, 92, n),
                        np.where(veh_cat == "Passenger Car", rng.uniform(65, 88, n), rng.uniform(72, 90, n)))
    sanctioned = np.round((coll_val * (ltv_orig / 100.0)) / 5000) * 5000

    tenure = np.where(veh_cat == "Two-Wheeler", rng.choice([24, 36], size=n),
                      rng.choice([36, 48, 60, 72], size=n))
    cibil = np.clip(rng.normal(730, 48, n).astype(int), 570, 865)
    rate = np.where(veh_cat == "Two-Wheeler", rng.uniform(11.0, 15.5, n),
                    np.where(veh_cat == "Passenger Car", rng.uniform(8.6, 11.2, n), rng.uniform(9.8, 13.5, n)))

    income = np.where(veh_cat == "Two-Wheeler", rng.uniform(22000, 65000, n), rng.uniform(45000, 260000, n))
    emi = _calc_emi(sanctioned, rate, tenure)
    existing_emi = income * rng.uniform(0.05, 0.25, size=n)
    foir_base = np.clip((emi + existing_emi) / income, 0.10, 0.82)

    accounts = pd.DataFrame({
        "loan_id": [f"VL-{200000 + i}" for i in range(n)],
        "origination_month": orig_months,
        "origination_quarter": orig_q,
        "state": states,
        "branch": branches,
        "branch_tier": tiers,
        "sanctioned_amount_inr": sanctioned,
        "interest_rate": rate,
        "tenure_months": tenure,
        "monthly_income_inr": income,
        "existing_emi_inr": existing_emi,
        "foir_base": foir_base,
        "cibil_score": cibil,
        "employment_type": emp_type,
        "collateral_type": "Hypothecated Vehicle",
        "collateral_value_orig_inr": coll_val,
        "ltv_origination_pct": ltv_orig,
        "vehicle_category": veh_cat,
    })
    return _simulate_panel(rng, "vehicle", accounts, _month_list("2024-07", 24), base_stress_hazard=0.05)


def generate_home_loans(rng: np.random.Generator, n: int = 1500) -> pd.DataFrame:
    states, branches, tiers = _pick_geography(rng, n)
    orig_months = rng.choice(_month_list("2023-06", 28), size=n)
    orig_q = pd.PeriodIndex(orig_months, freq="M").asfreq("Q").astype(str)

    prop_type = rng.choice(["Ready Apartment", "Under-Construction", "Independent House"], size=n, p=[0.52, 0.26, 0.22])
    rate_type = rng.choice(["Floating", "Fixed"], size=n, p=[0.84, 0.16])
    emp_type = rng.choice(["Salaried PSU", "Salaried Private", "Self-Employed"], size=n, p=[0.24, 0.50, 0.26])

    coll_val = np.round(np.clip(rng.lognormal(15.6, 0.50, n), 1800000, 18000000) / 50000) * 50000
    ltv_orig = rng.uniform(55, 85, size=n)
    sanctioned = np.round((coll_val * (ltv_orig / 100.0)) / 25000) * 25000

    tenure = rng.choice([120, 180, 240, 300], size=n, p=[0.12, 0.28, 0.42, 0.18])
    cibil = np.clip(rng.normal(755, 42, n).astype(int), 600, 880)
    rate = np.clip(9.15 - (cibil - 720) * 0.008 + rng.normal(0, 0.35, n), 8.15, 10.65)

    emi = _calc_emi(sanctioned, rate, tenure)
    income = np.maximum(emi / rng.uniform(0.24, 0.46, size=n), 45000)
    existing_emi = income * rng.uniform(0.03, 0.18, size=n)
    foir_base = np.clip((emi + existing_emi) / income, 0.18, 0.78)

    accounts = pd.DataFrame({
        "loan_id": [f"HL-{300000 + i}" for i in range(n)],
        "origination_month": orig_months,
        "origination_quarter": orig_q,
        "state": states,
        "branch": branches,
        "branch_tier": tiers,
        "sanctioned_amount_inr": sanctioned,
        "interest_rate": rate,
        "tenure_months": tenure,
        "monthly_income_inr": income,
        "existing_emi_inr": existing_emi,
        "foir_base": foir_base,
        "cibil_score": cibil,
        "employment_type": emp_type,
        "collateral_type": "Residential Property",
        "collateral_value_orig_inr": coll_val,
        "ltv_origination_pct": ltv_orig,
        "property_type": prop_type,
        "rate_type": rate_type,
    })
    return _simulate_panel(rng, "home", accounts, _month_list("2024-07", 24), base_stress_hazard=-0.55)


def generate_rbi_macro_context() -> pd.DataFrame:
    """Create a clearly labeled illustrative RBI macro context reference table."""
    rows = [
        ("Retail - Personal Loans", "Scheduled Commercial Banks (Reference Benchmark)", 1.7, 18.2,
         "Unsecured personal loans carry higher credit-loss sensitivity and elevated RBI risk-weight focus."),
        ("Retail - Vehicle Loans", "Scheduled Commercial Banks (Reference Benchmark)", 1.5, 14.6,
         "Vehicle finance stress varies across two-wheelers, passenger cars, and commercial freight cycles."),
        ("Retail - Housing Loans", "Scheduled Commercial Banks (Reference Benchmark)", 1.1, 13.8,
         "Housing loans exhibit lower historical GNPA due to collateral, though floating-rate resets stretch FOIR."),
    ]
    return pd.DataFrame(rows, columns=[
        "rbi_sector_bucket",
        "source_label",
        "illustrative_gnpa_pct",
        "illustrative_credit_growth_yoy_pct",
        "analytical_note",
    ])


def main() -> None:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    personal = generate_personal_loans(rng)
    vehicle = generate_vehicle_loans(rng)
    home = generate_home_loans(rng)
    rbi_ctx = generate_rbi_macro_context()

    personal.to_parquet(DATA_RAW_DIR / "personal_loans.parquet", index=False)
    vehicle.to_parquet(DATA_RAW_DIR / "vehicle_loans.parquet", index=False)
    home.to_parquet(DATA_RAW_DIR / "home_loans.parquet", index=False)
    rbi_ctx.to_csv(DATA_RAW_DIR / "rbi_macro_context.csv", index=False)

    print("Generated synthetic datasets:")
    for name, df in [("personal", personal), ("vehicle", vehicle), ("home", home)]:
        print(f"  {name}: {len(df):,} rows across {df['loan_id'].nunique():,} accounts")


if __name__ == "__main__":
    main()
