"""Built-in synthetic motor insurance dataset for instant exploration and testing."""

from __future__ import annotations

import numpy as np
import polars as pl


def generate_motor_sample(n_rows: int = 15_000, seed: int = 42) -> pl.DataFrame:
    """Generate a realistic motor insurance portfolio with known actuarial relativities.

    Includes:
    - Continuous numeric variables on original scales (driver_age, vehicle_age, vehicle_value)
    - Ordinal rating factor (bonus_malus)
    - Categorical factors including thin-exposure levels (vehicle_type='Sport')
    - Exposure in policy-years, Poisson claim_count, and Compound Poisson-Gamma claim_amount
    """
    rng = np.random.default_rng(seed)

    policy_id = np.arange(1, n_rows + 1, dtype=np.int64)
    driver_age = np.clip(rng.normal(42, 13, size=n_rows).round(), 18, 80).astype(np.int64)
    vehicle_age = np.clip(rng.exponential(5.5, size=n_rows).round(), 0, 20).astype(np.int64)
    vehicle_value = np.round(
        np.clip(rng.lognormal(mean=10.9, sigma=0.45, size=n_rows), 15_000, 280_000), 2
    )

    regions = np.array(["Southeast", "South", "Northeast", "Midwest", "North"])
    region_probs = np.array([0.42, 0.22, 0.18, 0.11, 0.07])
    region = rng.choice(regions, size=n_rows, p=region_probs)

    veh_types = np.array(["Hatch", "Sedan", "SUV", "Pickup", "Sport"])
    veh_probs = np.array([0.38, 0.28, 0.21, 0.10, 0.03])
    vehicle_type = rng.choice(veh_types, size=n_rows, p=veh_probs)

    fuels = np.array(["Flex", "Gasoline", "Diesel", "Electric"])
    fuel_probs = np.array([0.62, 0.20, 0.13, 0.05])
    fuel_type = rng.choice(fuels, size=n_rows, p=fuel_probs)

    bm_levels = np.array([f"BM_{i}" for i in range(1, 8)])
    bm_probs = np.array([0.24, 0.21, 0.18, 0.14, 0.10, 0.08, 0.05])
    bonus_malus = rng.choice(bm_levels, size=n_rows, p=bm_probs)

    # Earned policy-year exposure strictly positive in (0.05, 1.0]
    exposure = np.round(np.clip(rng.beta(3.0, 1.2, size=n_rows), 0.05, 1.0), 4)

    # True log-frequency linear predictor
    region_eff = {
        "Southeast": 0.00,
        "South": -0.14,
        "Northeast": 0.18,
        "Midwest": -0.06,
        "North": 0.25,
    }
    veh_eff = {
        "Hatch": 0.00,
        "Sedan": -0.08,
        "SUV": 0.12,
        "Pickup": 0.20,
        "Sport": 0.55,
    }
    fuel_eff = {
        "Flex": 0.00,
        "Gasoline": 0.05,
        "Diesel": 0.10,
        "Electric": -0.12,
    }
    bm_eff = {
        "BM_1": -0.35,
        "BM_2": -0.22,
        "BM_3": -0.10,
        "BM_4": 0.00,
        "BM_5": 0.18,
        "BM_6": 0.36,
        "BM_7": 0.55,
    }

    # U-shaped driver age effect (higher risk for young & senior drivers)
    age_centered = (driver_age - 45.0) / 15.0
    age_effect = 0.22 * (age_centered**2) - 0.18 * age_centered
    veh_age_effect = -0.025 * vehicle_age
    val_effect = 0.15 * np.log(vehicle_value / 55_000.0)

    eta_freq = (
        -2.25
        + age_effect
        + veh_age_effect
        + val_effect
        + np.vectorize(region_eff.get)(region)
        + np.vectorize(veh_eff.get)(vehicle_type)
        + np.vectorize(fuel_eff.get)(fuel_type)
        + np.vectorize(bm_eff.get)(bonus_malus)
    )
    lam = exposure * np.exp(eta_freq)
    claim_count = rng.poisson(lam).astype(np.int64)

    # Severity per claim (Gamma) -> total claim_amount (Tweedie compound Poisson-Gamma)
    eta_sev = (
        8.1
        + 0.45 * np.log(vehicle_value / 55_000.0)
        + np.where(vehicle_type == "Sport", 0.35, 0.0)
        + np.where(vehicle_type == "SUV", 0.15, 0.0)
        - 0.02 * vehicle_age
    )
    mean_sev = np.exp(eta_sev)
    gamma_shape = 4.0
    claim_amount = np.zeros(n_rows, dtype=np.float64)
    has_claims = claim_count > 0
    if np.any(has_claims):
        # Sum of N independent Gamma(shape, scale) is Gamma(N * shape, scale)
        total_shape = claim_count[has_claims] * gamma_shape
        scale = mean_sev[has_claims] / gamma_shape
        claim_amount[has_claims] = np.round(rng.gamma(total_shape, scale), 2)

    return pl.DataFrame(
        {
            "policy_id": policy_id,
            "driver_age": driver_age,
            "vehicle_age": vehicle_age,
            "vehicle_value": vehicle_value,
            "bonus_malus": bonus_malus,
            "region": region,
            "vehicle_type": vehicle_type,
            "fuel_type": fuel_type,
            "exposure": exposure,
            "claim_count": claim_count,
            "claim_amount": claim_amount,
        }
    )
