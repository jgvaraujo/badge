"""Tests for glum GLM fitting, pre-fit validation, standardization, and Emblem one-way diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from badge.data.profiler import infer_schema
from badge.data.sample import generate_motor_sample
from badge.data.schema import DisplayBandingSpec
from badge.diagnostics.one_way import compute_one_way_diagnostic
from badge.modeling.spec import ModelSpec, TermSpec
from badge.modeling.trainer import fit_glm_model
from badge.modeling.validator import validate_model_spec
from badge.storage.workspace import WorkspaceStore


def test_validation_catches_gamma_zeros_and_negative_exposure() -> None:
    df = generate_motor_sample(n_rows=600, seed=1)
    schema = infer_schema(df, dataset_id="ds", name="Sample")

    # Gamma on claim_amount containing zeros should error
    spec_gamma = ModelSpec(
        dataset_id="ds",
        name="Gamma Invalid",
        family="gamma",
        target="claim_amount",
        exposure="exposure",
        terms=[TermSpec(column="region", term_type="categorical")],
    )
    issues = validate_model_spec(df, schema, spec_gamma)
    assert any(i.severity == "error" and i.code == "gamma_non_positive" for i in issues)

    # Non-positive exposure should error
    bad_df = df.with_columns(
        pl.when(pl.col("policy_id") == 1).then(0.0).otherwise(pl.col("exposure")).alias("exposure")
    )
    spec_pois = ModelSpec(
        dataset_id="ds",
        name="Poisson Bad Exp",
        family="poisson",
        target="claim_count",
        exposure="exposure",
        terms=[TermSpec(column="region", term_type="categorical")],
    )
    issues_exp = validate_model_spec(bad_df, schema, spec_pois)
    assert any(i.severity == "error" and i.code == "exposure_non_positive" for i in issues_exp)


def test_standardization_preserves_original_scale_betas_and_predictions() -> None:
    df = generate_motor_sample(n_rows=2_500, seed=99)
    schema = infer_schema(df, dataset_id="ds", name="Sample")

    common_terms = [
        TermSpec(column="driver_age", term_type="linear"),
        TermSpec(column="vehicle_value", term_type="linear"),
        TermSpec(column="region", term_type="categorical"),
    ]
    spec_std = ModelSpec(
        dataset_id="ds",
        name="Std",
        family="poisson",
        target="claim_count",
        exposure="exposure",
        terms=common_terms,
        standardize_numeric=True,
    )
    spec_raw = spec_std.model_copy(update={"name": "Raw", "standardize_numeric": False})

    metrics_std, art_std, preds_std, _, _ = fit_glm_model(df, schema, spec_std)
    metrics_raw, art_raw, preds_raw, _, _ = fit_glm_model(df, schema, spec_raw)

    assert np.allclose(preds_std["fitted_mu"].to_numpy(), preds_raw["fitted_mu"].to_numpy(), rtol=1e-4)
    assert pytest.approx(metrics_std["deviance"], rel=1e-4) == metrics_raw["deviance"]

    # Betas reported in parameter_table must both be on original scale!
    beta_val_std = next(r["beta"] for r in art_std["parameter_table"] if r["term"] == "vehicle_value")
    beta_val_raw = next(r["beta"] for r in art_raw["parameter_table"] if r["term"] == "vehicle_value")
    assert pytest.approx(beta_val_std, rel=1e-3) == beta_val_raw


def test_all_five_glm_families_and_one_way_diagnostics(tmp_path: Path) -> None:
    store = WorkspaceStore(tmp_path)
    df = generate_motor_sample(n_rows=2_500, seed=42)
    # Add binary claim indicator for Binomial test
    df = df.with_columns((pl.col("claim_count") > 0).cast(pl.Float64).alias("has_claim"))
    schema = infer_schema(df, dataset_id="ds_all", name="Motor All")
    store.save_dataset(df, name="Motor All", source_filename="motor.parquet", schema=schema)

    terms = [
        TermSpec(column="driver_age", term_type="linear"),
        TermSpec(column="region", term_type="categorical"),
        TermSpec(column="vehicle_type", term_type="categorical"),
    ]

    # 1. Poisson
    m_pois = ModelSpec(
        dataset_id="ds_all", name="Pois", family="poisson", target="claim_count", exposure="exposure", terms=terms
    )
    metrics, art, preds, issues, ms = fit_glm_model(df, schema, m_pois)
    assert metrics["actual_to_expected"] == pytest.approx(1.0, abs=1e-3)
    assert art["base_levels"]["region"] == "Southeast"  # highest exposure
    assert art["base_levels"]["vehicle_type"] == "Hatch"  # highest exposure

    rec = store.save_model(
        dataset_id="ds_all",
        name="Pois",
        description="",
        family="poisson",
        link=art["resolved_link"],
        target="claim_count",
        exposure="exposure",
        weight=None,
        spec=m_pois.model_dump(),
        metrics=metrics,
        warnings=[w.model_dump() for w in issues if w.severity == "warning"],
        fit_time_ms=ms,
        artifact=art,
        predictions=preds,
    )

    # Check One-Way diagnostic on modeled categorical, modeled continuous, and unmodeled variable
    ow_cat = compute_one_way_diagnostic(store, rec.id, "vehicle_type")
    assert ow_cat["is_modeled"] is True
    assert ow_cat["base_level"] == "Hatch"
    base_pt = next(p for p in ow_cat["points"] if p["label"] == "Hatch")
    assert base_pt["is_base"] is True
    assert base_pt["relativity"] == 1.0

    ow_num = compute_one_way_diagnostic(
        store,
        rec.id,
        "driver_age",
        banding_override=DisplayBandingSpec(strategy="equal_width", n_bins=6),
    )
    assert ow_num["is_modeled"] is True
    assert len(ow_num["points"]) == 6
    assert all(p["relativity"] is not None for p in ow_num["points"])

    ow_unmodeled = compute_one_way_diagnostic(store, rec.id, "fuel_type")
    assert ow_unmodeled["is_modeled"] is False
    assert all(p["observed"] >= 0 and p["fitted_avg"] > 0 for p in ow_unmodeled["points"])

    # 2. Tweedie
    m_tw = ModelSpec(
        dataset_id="ds_all",
        name="Tweedie",
        family="tweedie",
        tweedie_power=1.5,
        target="claim_amount",
        exposure="exposure",
        terms=terms,
    )
    tw_metrics, _, _, _, _ = fit_glm_model(df, schema, m_tw)
    assert tw_metrics["deviance"] > 0

    # 3. Binomial
    m_bin = ModelSpec(
        dataset_id="ds_all", name="Binom", family="binomial", target="has_claim", terms=terms
    )
    bin_metrics, _, _, _, _ = fit_glm_model(df, schema, m_bin)
    assert bin_metrics["aic"] is not None

    # 4. Gaussian
    m_gau = ModelSpec(
        dataset_id="ds_all", name="Gauss", family="gaussian", target="vehicle_value", terms=[terms[0], terms[1]]
    )
    gau_metrics, _, _, _, _ = fit_glm_model(df, schema, m_gau)
    assert gau_metrics["deviance"] > 0

    # 5. Gamma (claims-only subset)
    sev_df = df.filter(pl.col("claim_amount") > 0)
    sev_schema = infer_schema(sev_df, dataset_id="ds_sev", name="Severity")
    m_gam = ModelSpec(
        dataset_id="ds_sev",
        name="Gamma",
        family="gamma",
        target="claim_amount",
        terms=[TermSpec(column="vehicle_value", term_type="linear"), TermSpec(column="region", term_type="categorical")],
    )
    gam_metrics, _, _, _, _ = fit_glm_model(sev_df, sev_schema, m_gam)
    assert gam_metrics["deviance"] > 0
