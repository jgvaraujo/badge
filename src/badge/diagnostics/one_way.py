"""One-Way diagnostic aggregations powered by Polars."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from scipy import stats as scipy_stats

from badge.data.banding import assign_display_bands
from badge.data.profiler import column_can_be_linear
from badge.data.schema import DatasetSchema, DisplayBandingSpec
from badge.modeling.spec import TermSpec
from badge.modeling.transforms import (
    TransformSpec,
    apply_transform_bases,
    evaluate_transform_effect,
    evaluate_transform_effect_se,
)
from badge.storage.workspace import WorkspaceStore


def _prepare_variant_axis(
    df: pl.DataFrame,
    variable: str,
    transform: TransformSpec | None,
) -> tuple[pl.DataFrame, str, bool | None]:
    """Build the One-Way axis for a transformed variant.

    Returns ``(df, axis_column, force_numeric)``. ``force_numeric`` is True/False
    when the transform dictates the axis type, otherwise None.
    """
    if transform is None:
        return df, variable, None
    if transform.kind == "group" and transform.group_map:
        mapping = {str(k): str(v) for k, v in transform.group_map.items()}
        axis = "_ow_axis"
        df = df.with_columns(
            pl.col(variable).cast(pl.String).fill_null("(Missing)").replace(mapping).alias(axis)
        )
        return df, axis, False
    if transform.is_identity():
        return df, variable, None

    raw = df[variable].cast(pl.Float64, strict=False).to_numpy().astype(np.float64)
    out = np.full(raw.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(raw)
    if finite.any():
        bases = apply_transform_bases(raw[finite], transform)
        out[finite] = np.asarray(bases[0][1], dtype=np.float64)
    axis = "_ow_axis"
    df = df.with_columns(pl.Series(axis, out, dtype=pl.Float64))
    return df, axis, True


def _inv_link(eta: float, link: str) -> float:
    if link == "log":
        return math.exp(max(min(eta, 50.0), -50.0))
    if link == "logit":
        if eta >= 0:
            z = math.exp(-min(eta, 50.0))
            return 1.0 / (1.0 + z)
        z = math.exp(max(eta, -50.0))
        return z / (1.0 + z)
    return eta


def _compute_base_eta(artifact: dict[str, Any]) -> float:
    """Linear predictor when all categoricals are at base and continuous features at ref_value."""
    param_table = artifact.get("parameter_table", [])
    for row in param_table:
        if row["term"] == "(Intercept)":
            return float(row["beta"])
    return 0.0


def compute_one_way_diagnostic(
    store: WorkspaceStore,
    model_id: str,
    variable: str,
    banding_override: DisplayBandingSpec | None = None,
    confidence_level: float = 0.95,
    variant_id: str | None = None,
    transform_override: TransformSpec | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute One-Way diagnostic series for any variable (modeled or unmodeled).

    Reads only the required columns from raw.parquet + predictions.parquet via Polars.
    """
    model_rec = store.get_model(model_id)
    schema: DatasetSchema = store.get_schema(model_rec.dataset_id)
    col_schema = schema.get_column(variable)
    artifact = store.load_model_artifact(model_id)

    target_col = model_rec.target
    exposure_col = model_rec.exposure
    weight_col = model_rec.weight
    resolved_link = str(artifact.get("resolved_link", model_rec.link))
    is_multiplicative = resolved_link in {"log", "logit"}

    needed_cols = list(
        dict.fromkeys(c for c in [variable, target_col, exposure_col, weight_col] if c)
    )
    raw_df = store.read_dataset(model_rec.dataset_id, columns=needed_cols)
    preds_df = store.scan_predictions(model_id).select(["fitted_mu", "linear_pred"]).collect()

    if raw_df.height != preds_df.height:
        raise ValueError("Row count mismatch between raw dataset and saved model predictions.")

    df = pl.concat([raw_df, preds_df], how="horizontal")

    denom_col = exposure_col or weight_col
    if denom_col is None:
        df = df.with_columns(pl.lit(1.0).alias("_denom"))
        denom_col = "_denom"
    else:
        df = df.with_columns(pl.col(denom_col).cast(pl.Float64).alias("_denom"))
        denom_col = "_denom"

    spec_terms_raw = artifact.get("spec", {}).get("terms", [])
    matched_terms = [t for t in spec_terms_raw if t.get("column") == variable]
    if variant_id:
        matched_terms = [
            t for t in matched_terms if str(t.get("variant_id", "basic")) == variant_id
        ]
    is_modeled = len(matched_terms) > 0
    # Prefer a categorical/ordinal variant for banding axis; else first term
    matched_term = next(
        (t for t in matched_terms if t.get("term_type") in {"categorical", "ordinal"}),
        matched_terms[0] if matched_terms else None,
    )
    term_type = matched_term["term_type"] if matched_term else None
    view_transform: TransformSpec | None = None
    if variant_id:
        if transform_override is not None:
            view_transform = (
                transform_override
                if isinstance(transform_override, TransformSpec)
                else TransformSpec.model_validate(transform_override)
            )
        elif matched_term is not None:
            view_transform = TransformSpec.model_validate(
                matched_term.get("transform") or {"kind": "identity"}
            )
    display_name = variable
    if variant_id and matched_term is not None:
        display_name = f"{variable} · {matched_term.get('label') or variant_id}"
    elif variant_id:
        display_name = f"{variable} · {variant_id}"
    numeric_scalers: dict[str, dict[str, float]] = artifact.get("numeric_scalers", {})
    term_meta: dict[str, dict[str, Any]] = artifact.get("term_meta", {})
    poly_cov: dict[str, list[list[float]]] = artifact.get("poly_cov", {})

    can_linear = bool(col_schema.can_be_linear) or column_can_be_linear(df[variable])
    is_linear_term = is_modeled and any(t.get("term_type") == "linear" for t in matched_terms)
    use_numeric_x = is_linear_term or (
        col_schema.semantic_type in {"integer", "float"} or can_linear
    )

    df, axis_col, force_numeric = _prepare_variant_axis(df, variable, view_transform)
    if force_numeric is True:
        use_numeric_x = True
        is_linear_term = True if is_modeled else is_linear_term
    elif force_numeric is False:
        use_numeric_x = False
        is_linear_term = False
        if matched_term is None:
            term_type = "categorical"

    banding_for_display = banding_override or col_schema.display_banding
    if use_numeric_x and banding_for_display is None:
        banding_for_display = DisplayBandingSpec(strategy="exposure_quantile", n_bins=10)

    effective_schema = col_schema.model_copy(update={"name": axis_col})
    if force_numeric is False:
        effective_schema = effective_schema.model_copy(update={"semantic_type": "categorical"})
    elif use_numeric_x:
        effective_schema = effective_schema.model_copy(
            update={
                "semantic_type": "float",
                "display_banding": banding_for_display,
            }
        )
        df = df.with_columns(pl.col(axis_col).cast(pl.Float64, strict=False).alias(axis_col))
        if variable in df.columns:
            df = df.with_columns(pl.col(variable).cast(pl.Float64, strict=False).alias("_raw_x"))

    banded_df, _ordered_labels, cuts = assign_display_bands(
        df=df,
        col_schema=effective_schema,
        spec_override=banding_for_display if use_numeric_x else banding_override,
        weight_col=denom_col,
    )

    is_numeric = use_numeric_x and (
        effective_schema.semantic_type in {"integer", "float"} or is_linear_term
    )

    agg_exprs: list[pl.Expr] = [
        pl.len().alias("n_obs"),
        pl.col("_denom").sum().alias("exposure"),
        pl.col(target_col).cast(pl.Float64).sum().alias("y_sum"),
        pl.col("fitted_mu").sum().alias("mu_sum"),
    ]
    if is_numeric:
        raw_x_col = "_raw_x" if "_raw_x" in df.columns else axis_col
        agg_exprs.append(
            (pl.col(raw_x_col).cast(pl.Float64) * pl.col("_denom")).sum().alias("wx_sum")
        )
        agg_exprs.append(
            pl.when(pl.col(raw_x_col).is_not_null())
            .then(pl.col("_denom"))
            .otherwise(0.0)
            .sum()
            .alias("wx_denom")
        )

    grouped = (
        banded_df.group_by(["_band_idx", "_band_label"]).agg(agg_exprs).sort("_band_idx")
    )

    total_exposure = float(grouped["exposure"].sum()) or 1.0
    portfolio_obs = float(grouped["y_sum"].sum()) / total_exposure
    portfolio_fit = float(grouped["mu_sum"].sum()) / total_exposure

    param_table: list[dict[str, Any]] = artifact.get("parameter_table", [])
    var_params = [
        row
        for row in param_table
        if row.get("source_column") == variable or row.get("term") == variable
    ]
    if variant_id:
        var_params = [
            row for row in var_params if str(row.get("variant_id", "basic")) == variant_id
        ]
    base_levels: dict[str, str] = artifact.get("base_levels", {})
    eta_base_all = _compute_base_eta(artifact)
    # Categorical params: prefer the first categorical/ordinal variant's levels
    cat_params = [r for r in var_params if r.get("term_type") in {"categorical", "ordinal"}]
    param_by_level = {str(r["level"]): r for r in cat_params}

    # Resolve design keys / raw refs for linear variants
    linear_term_specs: list[TermSpec] = []
    for t in matched_terms:
        if t.get("term_type") != "linear":
            continue
        linear_term_specs.append(TermSpec.model_validate(t))

    raw_ref_value: float | None = None
    for ts in linear_term_specs:
        meta = term_meta.get(ts.design_key(), {})
        if "raw_ref_value" in meta:
            raw_ref_value = float(meta["raw_ref_value"])
            break
    if raw_ref_value is None and variable in numeric_scalers:
        raw_ref_value = float(numeric_scalers[variable]["ref_value"])

    # Design-key base level for categorical variants
    cat_design_key = None
    if matched_term and matched_term.get("term_type") in {"categorical", "ordinal"}:
        cat_design_key = TermSpec.model_validate(matched_term).design_key()

    ref_value = raw_ref_value

    alpha = 1.0 - float(confidence_level)
    z = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))

    points: list[dict[str, Any]] = []
    for row in grouped.iter_rows(named=True):
        label = str(row["_band_label"])
        exp_val = float(row["exposure"])
        y_sum = float(row["y_sum"])
        mu_sum = float(row["mu_sum"])
        obs_avg = y_sum / exp_val if exp_val > 0 else 0.0
        fit_avg = mu_sum / exp_val if exp_val > 0 else 0.0
        a_to_e = (obs_avg / fit_avg) if abs(fit_avg) > 1e-12 else None

        x_mean: float | None = None
        if is_numeric and float(row.get("wx_denom", 0.0) or 0.0) > 0:
            x_mean = float(row["wx_sum"]) / float(row["wx_denom"])

        beta_val: float | None = None
        se_val: float | None = None
        is_base = False

        if is_modeled:
            if term_type in {"categorical", "ordinal"} and not is_linear_term:
                p = param_by_level.get(label)
                if p is not None:
                    beta_val = float(p["beta"])
                    se_val = float(p["se"]) if p["se"] is not None else None
                    is_base = bool(p["is_base"])
            elif is_linear_term and x_mean is not None and ref_value is not None:
                beta_val = 0.0
                se_parts: list[float | None] = []
                for ts in linear_term_specs:
                    design_key = ts.design_key()
                    meta = term_meta.get(design_key, {})
                    formula_cols = meta.get("formula_columns") or [design_key]
                    transform = TransformSpec.model_validate(
                        meta.get("transform") or ts.transform.model_dump()
                    )
                    betas: list[float] = []
                    ses: list[float | None] = []
                    for fc in formula_cols:
                        # Match parameter rows by source + suffix level
                        suffix = numeric_scalers.get(fc, {}).get("base_suffix") or ""
                        level_name = f"(Slope {suffix})" if suffix else "(Slope)"
                        prow = next(
                            (
                                r
                                for r in var_params
                                if r.get("term_type") == "linear"
                                and r.get("variant_id", "basic") == ts.variant_id
                                and r.get("level") == level_name
                            ),
                            None,
                        )
                        if prow is None and len(formula_cols) == 1:
                            prow = next(
                                (
                                    r
                                    for r in var_params
                                    if r.get("term_type") == "linear"
                                    and r.get("variant_id", "basic") == ts.variant_id
                                ),
                                None,
                            )
                        if prow is None:
                            continue
                        betas.append(float(prow["beta"]))
                        ses.append(float(prow["se"]) if prow["se"] is not None else None)

                    if not betas:
                        continue
                    contrib = evaluate_transform_effect(
                        x_mean, transform, betas, ref_value
                    )
                    beta_val += contrib
                    cov = None
                    if design_key in poly_cov:
                        cov = np.asarray(poly_cov[design_key], dtype=np.float64)
                    se_c = evaluate_transform_effect_se(
                        x_mean, transform, cov, ref_value, se_fallback=ses
                    )
                    se_parts.append(se_c)
                if se_parts and all(s is not None for s in se_parts):
                    se_val = math.sqrt(sum(float(s) ** 2 for s in se_parts))  # type: ignore[arg-type]
                elif len(linear_term_specs) == 1 and se_parts:
                    se_val = se_parts[0]

        relativity: float | None = None
        rel_ci_low: float | None = None
        rel_ci_high: float | None = None
        model_base: float | None = None
        model_base_low: float | None = None
        model_base_high: float | None = None
        lp_low: float | None = None
        lp_high: float | None = None

        if beta_val is not None:
            relativity = math.exp(beta_val) if is_multiplicative else beta_val
            model_base = _inv_link(eta_base_all + beta_val, resolved_link)
            if se_val is not None and math.isfinite(se_val):
                lo_lp = beta_val - z * se_val
                hi_lp = beta_val + z * se_val
                lp_low = round(lo_lp, 6)
                lp_high = round(hi_lp, 6)
                rel_ci_low = round(math.exp(lo_lp) if is_multiplicative else lo_lp, 6)
                rel_ci_high = round(math.exp(hi_lp) if is_multiplicative else hi_lp, 6)
                model_base_low = round(_inv_link(eta_base_all + lo_lp, resolved_link), 6)
                model_base_high = round(_inv_link(eta_base_all + hi_lp, resolved_link), 6)

        obs_rel = (
            (obs_avg / portfolio_obs)
            if is_multiplicative and abs(portfolio_obs) > 1e-12
            else (obs_avg - portfolio_obs)
        )
        fit_rel = (
            (fit_avg / portfolio_fit)
            if is_multiplicative and abs(portfolio_fit) > 1e-12
            else (fit_avg - portfolio_fit)
        )

        points.append(
            {
                "band_index": int(row["_band_idx"]),
                "label": label,
                "n_obs": int(row["n_obs"]),
                "exposure": round(exp_val, 4),
                "exposure_pct": round(100.0 * exp_val / total_exposure, 2),
                "x_mean": round(x_mean, 4) if x_mean is not None else None,
                "observed": round(obs_avg, 6),
                "fitted_avg": round(fit_avg, 6),
                "actual_to_expected": round(a_to_e, 4) if a_to_e is not None else None,
                "observed_rel": round(obs_rel, 6),
                "fitted_rel": round(fit_rel, 6),
                "is_base": is_base,
                "beta": round(beta_val, 6) if beta_val is not None else None,
                "se": round(se_val, 6) if se_val is not None else None,
                "lp_low": lp_low,
                "lp_high": lp_high,
                "relativity": round(relativity, 6) if relativity is not None else None,
                "rel_ci_low": rel_ci_low,
                "rel_ci_high": rel_ci_high,
                "model_base": round(model_base, 6) if model_base is not None else None,
                "model_base_low": model_base_low,
                "model_base_high": model_base_high,
            }
        )

    effective_banding = (
        (banding_for_display or DisplayBandingSpec()).model_dump() if is_numeric else None
    )

    return {
        "model_id": model_id,
        "dataset_id": model_rec.dataset_id,
        "variable": display_name,
        "semantic_type": col_schema.semantic_type,
        "is_numeric": is_numeric,
        "is_modeled": is_modeled,
        "term_type": term_type,
        "base_level": base_levels.get(cat_design_key or variable),
        "ref_value": round(ref_value, 4) if ref_value is not None else None,
        "family": model_rec.family,
        "link": resolved_link,
        "is_multiplicative": is_multiplicative,
        "portfolio_observed": round(portfolio_obs, 6),
        "portfolio_fitted": round(portfolio_fit, 6),
        "total_exposure": round(total_exposure, 4),
        "display_banding": effective_banding,
        "cuts": [round(c, 4) for c in cuts],
        "points": points,
        "factor_table": var_params,
        "confidence_level": confidence_level,
    }


def compute_one_way_univariate(
    store: WorkspaceStore,
    dataset_id: str,
    variable: str,
    target: str,
    exposure: str | None = None,
    weight: str | None = None,
    banding_override: DisplayBandingSpec | None = None,
    confidence_level: float = 0.95,
    variant_id: str | None = None,
    transform_override: TransformSpec | dict[str, Any] | None = None,
    variant_label: str | None = None,
) -> dict[str, Any]:
    """One-Way observed + exposure only (no fitted model required)."""
    schema: DatasetSchema = store.get_schema(dataset_id)
    col_schema = schema.get_column(variable)

    needed_cols = list(dict.fromkeys(c for c in [variable, target, exposure, weight] if c))
    df = store.read_dataset(dataset_id, columns=needed_cols)

    denom_src = exposure or weight
    if denom_src is None:
        df = df.with_columns(pl.lit(1.0).alias("_denom"))
        denom_col = "_denom"
    else:
        df = df.with_columns(pl.col(denom_src).cast(pl.Float64).alias("_denom"))
        denom_col = "_denom"

    can_linear = bool(col_schema.can_be_linear) or column_can_be_linear(df[variable])
    use_numeric_x = col_schema.semantic_type in {"integer", "float"} or can_linear
    view_transform: TransformSpec | None = None
    if transform_override is not None:
        view_transform = (
            transform_override
            if isinstance(transform_override, TransformSpec)
            else TransformSpec.model_validate(transform_override)
        )
    df, axis_col, force_numeric = _prepare_variant_axis(df, variable, view_transform)
    if force_numeric is True:
        use_numeric_x = True
    elif force_numeric is False:
        use_numeric_x = False
    display_name = (
        f"{variable} · {variant_label or variant_id}" if variant_id else variable
    )

    banding_for_display = banding_override or col_schema.display_banding
    if use_numeric_x and banding_for_display is None:
        banding_for_display = DisplayBandingSpec(strategy="exposure_quantile", n_bins=10)

    effective_schema = col_schema.model_copy(update={"name": axis_col})
    if force_numeric is False:
        effective_schema = effective_schema.model_copy(update={"semantic_type": "categorical"})
    elif use_numeric_x:
        effective_schema = effective_schema.model_copy(
            update={"semantic_type": "float", "display_banding": banding_for_display}
        )
        df = df.with_columns(pl.col(axis_col).cast(pl.Float64, strict=False).alias(axis_col))

    banded_df, _ordered_labels, cuts = assign_display_bands(
        df=df,
        col_schema=effective_schema,
        spec_override=banding_for_display if use_numeric_x else banding_override,
        weight_col=denom_col,
    )

    is_numeric = use_numeric_x and (
        effective_schema.semantic_type in {"integer", "float"}
    )

    agg_exprs: list[pl.Expr] = [
        pl.len().alias("n_obs"),
        pl.col("_denom").sum().alias("exposure"),
        pl.col(target).cast(pl.Float64).sum().alias("y_sum"),
    ]
    if is_numeric:
        agg_exprs.append(
            (pl.col(axis_col).cast(pl.Float64) * pl.col("_denom")).sum().alias("wx_sum")
        )
        agg_exprs.append(
            pl.when(pl.col(axis_col).is_not_null())
            .then(pl.col("_denom"))
            .otherwise(0.0)
            .sum()
            .alias("wx_denom")
        )

    grouped = (
        banded_df.group_by(["_band_idx", "_band_label"]).agg(agg_exprs).sort("_band_idx")
    )
    total_exposure = float(grouped["exposure"].sum()) or 1.0
    portfolio_obs = float(grouped["y_sum"].sum()) / total_exposure

    points: list[dict[str, Any]] = []
    for row in grouped.iter_rows(named=True):
        label = str(row["_band_label"])
        exp_val = float(row["exposure"])
        y_sum = float(row["y_sum"])
        obs_avg = y_sum / exp_val if exp_val > 0 else 0.0
        x_mean: float | None = None
        if is_numeric and float(row.get("wx_denom", 0.0) or 0.0) > 0:
            x_mean = float(row["wx_sum"]) / float(row["wx_denom"])
        obs_rel = (
            (obs_avg / portfolio_obs) if abs(portfolio_obs) > 1e-12 else 0.0
        )
        points.append(
            {
                "band_index": int(row["_band_idx"]),
                "label": label,
                "n_obs": int(row["n_obs"]),
                "exposure": round(exp_val, 4),
                "exposure_pct": round(100.0 * exp_val / total_exposure, 2),
                "x_mean": round(x_mean, 4) if x_mean is not None else None,
                "observed": round(obs_avg, 6),
                "fitted_avg": 0.0,
                "actual_to_expected": None,
                "observed_rel": round(obs_rel, 6),
                "fitted_rel": 0.0,
                "is_base": False,
                "beta": None,
                "se": None,
                "lp_low": None,
                "lp_high": None,
                "relativity": None,
                "rel_ci_low": None,
                "rel_ci_high": None,
                "model_base": None,
                "model_base_low": None,
                "model_base_high": None,
            }
        )

    effective_banding = (
        (banding_for_display or DisplayBandingSpec()).model_dump() if is_numeric else None
    )

    return {
        "model_id": None,
        "dataset_id": dataset_id,
        "variable": display_name,
        "semantic_type": col_schema.semantic_type,
        "is_numeric": is_numeric,
        "is_modeled": False,
        "term_type": None,
        "base_level": None,
        "ref_value": None,
        "family": None,
        "link": None,
        "is_multiplicative": True,
        "portfolio_observed": round(portfolio_obs, 6),
        "portfolio_fitted": 0.0,
        "total_exposure": round(total_exposure, 4),
        "display_banding": effective_banding,
        "cuts": [round(c, 4) for c in cuts],
        "points": points,
        "factor_table": [],
        "confidence_level": confidence_level,
        "univariate": True,
    }


def compute_banding_preview(
    store: WorkspaceStore,
    dataset_id: str,
    variable: str,
    banding_override: DisplayBandingSpec | None = None,
) -> dict[str, Any]:
    """Compute a fast Polars distribution preview of display bands for Data Studio."""
    schema = store.get_schema(dataset_id)
    col_schema = schema.get_column(variable)
    exposure_col = next((c.name for c in schema.columns if c.role == "exposure"), None)

    needed = list(dict.fromkeys(c for c in [variable, exposure_col] if c))
    df = store.read_dataset(dataset_id, columns=needed)
    if exposure_col:
        df = df.with_columns(pl.col(exposure_col).cast(pl.Float64).alias("_w"))
    else:
        df = df.with_columns(pl.lit(1.0).alias("_w"))

    banded, _labels, cuts = assign_display_bands(
        df=df,
        col_schema=col_schema,
        spec_override=banding_override,
        weight_col="_w",
    )

    agg = (
        banded.group_by(["_band_idx", "_band_label"])
        .agg(pl.len().alias("n_obs"), pl.col("_w").sum().alias("exposure"))
        .sort("_band_idx")
    )
    total_exp = float(agg["exposure"].sum()) or 1.0
    total_n = int(agg["n_obs"].sum()) or 1

    bands = [
        {
            "band_index": int(r["_band_idx"]),
            "label": str(r["_band_label"]),
            "n_obs": int(r["n_obs"]),
            "obs_pct": round(100.0 * int(r["n_obs"]) / total_n, 2),
            "exposure": round(float(r["exposure"]), 4),
            "exposure_pct": round(100.0 * float(r["exposure"]) / total_exp, 2),
        }
        for r in agg.iter_rows(named=True)
    ]

    return {
        "dataset_id": dataset_id,
        "variable": variable,
        "semantic_type": col_schema.semantic_type,
        "cuts": [round(c, 4) for c in cuts],
        "bands": bands,
    }
