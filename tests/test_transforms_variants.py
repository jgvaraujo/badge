"""Tests for term variants, transforms, missing policies, and grouping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from badge.data.profiler import infer_schema
from badge.data.sample import generate_motor_sample
from badge.modeling.spec import (
    ColumnModelingSettings,
    MissingPolicy,
    ModelSpec,
    TermSpec,
)
from badge.modeling.trainer import fit_glm_model
from badge.modeling.transforms import (
    TransformSpec,
    apply_transform_bases,
    check_transform_domain,
    remap_categorical_levels,
)
from badge.modeling.validator import validate_model_spec


def test_transform_bases_poly_and_log() -> None:
    x = np.array([1.0, 2.0, 4.0])
    poly = TransformSpec(kind="poly", degree=2)
    bases = apply_transform_bases(x, poly)
    assert [s for s, _ in bases] == ["poly_1", "poly_2"]
    assert np.allclose(bases[0][1], x)
    assert np.allclose(bases[1][1], x**2)

    log_t = TransformSpec(kind="log")
    assert check_transform_domain(log_t, np.array([0.0, 1.0])) is not None
    assert check_transform_domain(log_t, np.array([0.5, 1.0])) is None
    log_bases = apply_transform_bases(x, log_t)
    assert log_bases[0][0] == "log"
    assert np.allclose(log_bases[0][1], np.log(x))


def test_manual_expression_log_x_plus_one() -> None:
    x = np.array([0.0, 1.0, 3.0])
    t = TransformSpec(kind="manual", expression="log(x + 1) + 2")
    assert check_transform_domain(t, x) is None
    bases = apply_transform_bases(x, t)
    assert bases[0][0] == "manual"
    assert np.allclose(bases[0][1], np.log(x + 1) + 2)

    bad = TransformSpec(kind="manual", expression="__import__('os')")
    assert check_transform_domain(bad, x) is not None


def test_fit_with_manual_expression() -> None:
    df = generate_motor_sample(n_rows=1_200, seed=19)
    schema = infer_schema(df, dataset_id="ds", name="Sample")
    spec = ModelSpec(
        dataset_id="ds",
        name="Manual Fn",
        family="poisson",
        target="claim_count",
        exposure="exposure",
        terms=[
            TermSpec(
                column="vehicle_value",
                term_type="linear",
                variant_id="fn1",
                label="log(x+1)+2",
                transform=TransformSpec(kind="manual", expression="log(x + 1) + 2"),
            ),
            TermSpec(column="region", term_type="categorical"),
        ],
    )
    metrics, artifact, _, issues, _ = fit_glm_model(df, schema, spec)
    assert metrics["n_obs"] == 1200
    assert any(r.get("source_column") == "vehicle_value" for r in artifact["parameter_table"])
    assert not any(i.severity == "error" for i in issues)


def test_clip_before_log_domain() -> None:
    x = np.array([-1.0, 0.0, 2.0])
    t = TransformSpec(kind="log", clip_min=0.1)
    assert check_transform_domain(t, x) is None
    bases = apply_transform_bases(x, t)
    assert np.all(np.isfinite(bases[0][1]))


def test_group_remap() -> None:
    levels = ["A", "B", "C", "A"]
    t = TransformSpec(kind="group", group_map={"A": "AB", "B": "AB", "C": "C"})
    assert remap_categorical_levels(levels, t) == ["AB", "AB", "C", "AB"]


def test_backward_compat_term_spec_defaults() -> None:
    term = TermSpec(column="region", term_type="categorical")
    assert term.variant_id == "basic"
    assert term.label == "Básico"
    assert term.transform.kind == "identity"
    assert term.design_key() == "region"


def test_fit_with_poly_and_log_variants() -> None:
    df = generate_motor_sample(n_rows=2_000, seed=7)
    schema = infer_schema(df, dataset_id="ds", name="Sample")
    # vehicle_value is strictly positive — safe for log
    spec = ModelSpec(
        dataset_id="ds",
        name="Multi Variant",
        family="poisson",
        target="claim_count",
        exposure="exposure",
        terms=[
            TermSpec(
                column="vehicle_value",
                term_type="linear",
                variant_id="basic",
                label="Básico",
            ),
            TermSpec(
                column="vehicle_value",
                term_type="linear",
                variant_id="log1",
                label="log",
                transform=TransformSpec(kind="log"),
            ),
            TermSpec(
                column="driver_age",
                term_type="linear",
                variant_id="poly2",
                label="Polinômio grau 2",
                transform=TransformSpec(kind="poly", degree=2),
            ),
            TermSpec(column="region", term_type="categorical"),
        ],
        standardize_numeric=True,
    )
    metrics, artifact, preds, issues, _ = fit_glm_model(df, schema, spec)
    assert metrics["n_obs"] == 2000
    assert preds.height == 2000
    assert metrics["n_params"] >= 5
    vv_rows = [r for r in artifact["parameter_table"] if r.get("source_column") == "vehicle_value"]
    age_rows = [r for r in artifact["parameter_table"] if r.get("source_column") == "driver_age"]
    assert len(vv_rows) >= 2  # basic + log
    assert len(age_rows) >= 2  # poly_1 + poly_2
    assert not any(i.severity == "error" for i in issues)


def test_fit_with_categorical_grouping() -> None:
    df = generate_motor_sample(n_rows=1_500, seed=3)
    schema = infer_schema(df, dataset_id="ds", name="Sample")
    regions = sorted(df["region"].unique().to_list())
    assert len(regions) >= 2
    group_map = {regions[0]: "G1", regions[1]: "G1"}
    for r in regions[2:]:
        group_map[r] = r

    spec = ModelSpec(
        dataset_id="ds",
        name="Grouped Region",
        family="poisson",
        target="claim_count",
        exposure="exposure",
        terms=[
            TermSpec(
                column="region",
                term_type="categorical",
                variant_id="grp1",
                label="Região agrupada",
                transform=TransformSpec(kind="group", group_map=group_map),
            ),
            TermSpec(column="driver_age", term_type="linear"),
        ],
    )
    metrics, artifact, _, issues, _ = fit_glm_model(df, schema, spec)
    assert metrics["n_obs"] == 1500
    region_levels = {
        r["level"]
        for r in artifact["parameter_table"]
        if r.get("source_column") == "region"
    }
    assert "G1" in region_levels
    assert not any(i.severity == "error" for i in issues)


def test_missing_policy_error_blocks_fit() -> None:
    df = generate_motor_sample(n_rows=800, seed=11)
    df = df.with_columns(
        pl.when(pl.int_range(0, pl.len()) < 10)
        .then(None)
        .otherwise(pl.col("region"))
        .alias("region")
    )
    schema = infer_schema(df, dataset_id="ds", name="Sample")
    spec = ModelSpec(
        dataset_id="ds",
        name="Missing Error",
        family="poisson",
        target="claim_count",
        exposure="exposure",
        terms=[TermSpec(column="region", term_type="categorical")],
        column_settings=[
            ColumnModelingSettings(
                column="region",
                missing=MissingPolicy(strategy="error"),
            )
        ],
    )
    issues = validate_model_spec(df, schema, spec)
    assert any(i.code == "predictor_nulls_blocked" for i in issues)
    with pytest.raises(ValueError, match="Pre-fit validation failed"):
        fit_glm_model(df, schema, spec)


def test_one_way_univariate_without_model(tmp_path: Path) -> None:
    from badge.diagnostics.one_way import compute_one_way_univariate
    from badge.storage.workspace import WorkspaceStore

    store = WorkspaceStore(tmp_path)
    df = generate_motor_sample(n_rows=800, seed=21)
    schema = infer_schema(df, dataset_id="ds_uni", name="Uni")
    store.save_dataset(df, name="Uni", source_filename="motor.parquet", schema=schema)
    result = compute_one_way_univariate(
        store=store,
        dataset_id=schema.dataset_id,
        variable="region",
        target="claim_count",
        exposure="exposure",
    )
    assert result["univariate"] is True
    assert result["is_modeled"] is False
    assert result["model_id"] is None
    assert len(result["points"]) >= 2
    assert all(p["fitted_avg"] == 0.0 for p in result["points"])
    assert result["portfolio_observed"] > 0


def test_missing_level_policy_for_categorical() -> None:
    df = generate_motor_sample(n_rows=800, seed=12)
    df = df.with_columns(
        pl.when(pl.int_range(0, pl.len()) < 15)
        .then(None)
        .otherwise(pl.col("region"))
        .alias("region")
    )
    schema = infer_schema(df, dataset_id="ds", name="Sample")
    spec = ModelSpec(
        dataset_id="ds",
        name="Missing Level",
        family="poisson",
        target="claim_count",
        exposure="exposure",
        terms=[TermSpec(column="region", term_type="categorical")],
        column_settings=[
            ColumnModelingSettings(
                column="region",
                missing=MissingPolicy(strategy="level", missing_level="Unknown"),
            )
        ],
    )
    _, artifact, _, issues, _ = fit_glm_model(df, schema, spec)
    levels = {r["level"] for r in artifact["parameter_table"] if r.get("source_column") == "region"}
    assert "Unknown" in levels
    assert not any(i.severity == "error" for i in issues)
