"""Tests for glum GLM fitting, pre-fit validation, standardization, and one-way diagnostics."""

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


def test_non_numeric_linear_is_blocked() -> None:
    df = generate_motor_sample(n_rows=800, seed=5)
    schema = infer_schema(df, dataset_id="ds", name="Sample")
    spec = ModelSpec(
        dataset_id="ds",
        name="Bad Linear",
        family="poisson",
        target="claim_count",
        exposure="exposure",
        terms=[TermSpec(column="region", term_type="linear")],
    )
    issues = validate_model_spec(df, schema, spec)
    assert any(i.severity == "error" and i.code == "non_numeric_linear" for i in issues)


def test_ordinal_numeric_as_linear_one_way(tmp_path: Path) -> None:
    """Ordinal columns that are numeric-convertible must compute x_mean when used as linear."""
    store = WorkspaceStore(tmp_path)
    df = generate_motor_sample(n_rows=2_000, seed=11)
    # Make an ordinal-looking numeric column stored as string integers
    df = df.with_columns(pl.col("bonus_malus").str.extract(r"(\d+)").alias("bm_ord"))
    schema = infer_schema(df, dataset_id="ds_ord", name="Ord")
    # Force semantic_type ordinal while keeping can_be_linear True via profiling
    cols = schema.columns
    for i, c in enumerate(cols):
        if c.name == "bm_ord":
            cols[i] = c.model_copy(
                update={
                    "semantic_type": "ordinal",
                    "can_be_linear": True,
                    "ordinal_order": sorted(df["bm_ord"].drop_nulls().unique().to_list()),
                }
            )
    schema = schema.model_copy(update={"columns": cols})
    store.save_dataset(df, name="Ord", source_filename="ord.parquet", schema=schema)

    spec = ModelSpec(
        dataset_id="ds_ord",
        name="Ord Linear",
        family="poisson",
        target="claim_count",
        exposure="exposure",
        terms=[
            TermSpec(column="bm_ord", term_type="linear"),
            TermSpec(column="region", term_type="categorical"),
        ],
    )
    issues = validate_model_spec(df, schema, spec)
    assert not any(i.code == "non_numeric_linear" for i in issues)

    metrics, art, preds, _, ms = fit_glm_model(df, schema, spec)
    assert metrics["deviance"] > 0
    rec = store.save_model(
        dataset_id="ds_ord",
        name="Ord Linear",
        description="",
        family="poisson",
        link=art["resolved_link"],
        target="claim_count",
        exposure="exposure",
        weight=None,
        spec=spec.model_dump(),
        metrics=metrics,
        warnings=[],
        fit_time_ms=ms,
        artifact=art,
        predictions=preds,
    )
    ow = compute_one_way_diagnostic(
        store,
        rec.id,
        "bm_ord",
        banding_override=DisplayBandingSpec(strategy="exact", n_bins=10),
    )
    assert ow["is_modeled"] is True
    assert any(p.get("x_mean") is not None for p in ow["points"])


def test_transforms_log_sqrt_poly_and_manual(tmp_path: Path) -> None:
    from badge.modeling.transforms import (
        TransformSpec,
        apply_transform_bases,
        check_transform_domain,
        validate_manual_expression,
    )

    x = np.array([1.0, 2.0, 4.0, 8.0])
    assert check_transform_domain("log", x) is None
    assert check_transform_domain("log", np.array([0.0, 1.0])) is not None
    assert check_transform_domain("sqrt", np.array([-1.0, 1.0])) is not None
    assert check_transform_domain("log1p", np.array([-1.0, 0.0])) is not None

    validate_manual_expression("log(x) + 1")
    with pytest.raises(ValueError):
        validate_manual_expression("__import__('os').system('x')")
    with pytest.raises(ValueError):
        validate_manual_expression("sin(x)")

    bases_log = apply_transform_bases(x, TransformSpec(kind="log"))
    assert len(bases_log) == 1
    np.testing.assert_allclose(bases_log[0][1], np.log(x))

    bases_poly = apply_transform_bases(x, TransformSpec(kind="poly", degree=3))
    assert [s for s, _ in bases_poly] == ["poly_1", "poly_2", "poly_3"]

    store = WorkspaceStore(tmp_path)
    df = generate_motor_sample(n_rows=2_000, seed=21)
    schema = infer_schema(df, dataset_id="ds_tr", name="TR")
    store.save_dataset(df, name="TR", source_filename="tr.parquet", schema=schema)

    for kind, kwargs in [
        ("log", {}),
        ("sqrt", {}),
        ("poly", {"degree": 2}),
        ("poly", {"degree": 3}),
        ("manual", {"expression": "log(x)"}),
    ]:
        spec = ModelSpec(
            dataset_id="ds_tr",
            name=f"Tr {kind}",
            family="poisson",
            target="claim_count",
            exposure="exposure",
            terms=[
                TermSpec(
                    column="vehicle_value",
                    term_type="linear",
                    transform=TransformSpec(kind=kind, **kwargs),  # type: ignore[arg-type]
                ),
                TermSpec(column="region", term_type="categorical"),
            ],
        )
        issues = validate_model_spec(df, schema, spec)
        assert not any(i.severity == "error" for i in issues), issues
        metrics, art, preds, _, ms = fit_glm_model(df, schema, spec)
        assert metrics["deviance"] > 0
        # Transform metadata persisted for One-Way
        vv_info = art["term_info"]["vehicle_value"]
        assert vv_info.get("transform") is not None
        assert vv_info["transform"]["kind"] == kind

        rec = store.save_model(
            dataset_id="ds_tr",
            name=f"Tr {kind}",
            description="",
            family="poisson",
            link=art["resolved_link"],
            target="claim_count",
            exposure="exposure",
            weight=None,
            spec=spec.model_dump(),
            metrics=metrics,
            warnings=[],
            fit_time_ms=ms,
            artifact=art,
            predictions=preds,
        )
        ow = compute_one_way_diagnostic(
            store,
            rec.id,
            "vehicle_value",
            banding_override=DisplayBandingSpec(strategy="equal_width", n_bins=5),
        )
        assert ow["is_modeled"] is True
        assert all(p["x_mean"] is not None for p in ow["points"])
        assert all(p["relativity"] is not None for p in ow["points"])
