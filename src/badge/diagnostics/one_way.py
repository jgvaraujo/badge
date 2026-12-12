"""One-Way diagnostic aggregations powered by Polars."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl

from badge.data.banding import assign_display_bands
from badge.data.profiler import column_can_be_linear
from badge.data.schema import DatasetSchema, DisplayBandingSpec
from badge.modeling.transforms import (
    TransformSpec,
    evaluate_transform_effect,
    evaluate_transform_effect_se,
)
from badge.storage.workspace import WorkspaceStore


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
    intercept = 0.0
    for row in param_table:
        if row["term"] == "(Intercept)":
            intercept = float(row["beta"])
            break
    # Continuous contributions at ref_value are zero by construction
    # (effect is defined relative to portfolio reference).
    return intercept


def compute_one_way_diagnostic(
    store: WorkspaceStore,
    model_id: str,
    variable: str,
    banding_override: DisplayBandingSpec | None = None,
    confidence_level: float = 0.95,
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

    needed_cols = list(dict.fromkeys(c for c in [variable, target_col, exposure_col, weight_col] if c))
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

    # Spec / term metadata
    spec_terms = artifact.get("spec", {}).get("terms", [])
    matched_term = next((t for t in spec_terms if t["column"] == variable), None)
    is_modeled = matched_term is not None
    term_type = matched_term["term_type"] if matched_term else None
    term_info: dict[str, Any] = artifact.get("term_info", {}).get(variable, {})
    numeric_scalers: dict[str, dict[str, float]] = artifact.get("numeric_scalers", {})
    term_covariances: dict[str, list[list[float]]] = artifact.get("term_covariances", {})

    # Can compute continuous effects if term is linear OR column is numerically castable
    can_linear = bool(col_schema.can_be_linear) or column_can_be_linear(df[variable])
    is_linear_term = is_modeled and term_type == "linear"
    use_numeric_x = is_linear_term or (
        col_schema.semantic_type in {"integer", "float"} or can_linear
    )

    # For linear terms on ordinal/string-numeric columns, ensure display banding exists
    banding_for_display = banding_override or col_schema.display_banding
    if use_numeric_x and banding_for_display is None:
        banding_for_display = DisplayBandingSpec(strategy="exposure_quantile", n_bins=10)

    # Temporarily treat as numeric for banding when linear on castable ordinal
    effective_schema = col_schema
    if is_linear_term and col_schema.semantic_type not in {"integer", "float"} and can_linear:
        effective_schema = col_schema.model_copy(
            update={
                "semantic_type": "float",
                "display_banding": banding_for_display,
            }
        )
        # Cast variable to float for banding aggregations
        df = df.with_columns(pl.col(variable).cast(pl.Float64, strict=False).alias(variable))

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
        agg_exprs.append(
            (pl.col(variable).cast(pl.Float64) * pl.col("_denom")).sum().alias("wx_sum")
        )
        agg_exprs.append(
            pl.when(pl.col(variable).is_not_null())
            .then(pl.col("_denom"))
            .otherwise(0.0)
            .sum()
            .alias("wx_denom")
        )

    grouped = (
        banded_df.group_by(["_band_idx", "_band_label"])
        .agg(agg_exprs)
        .sort("_band_idx")
    )

    total_exposure = float(grouped["exposure"].sum()) or 1.0
    portfolio_obs = float(grouped["y_sum"].sum()) / total_exposure
    portfolio_fit = float(grouped["mu_sum"].sum()) / total_exposure

    param_table: list[dict[str, Any]] = artifact.get("parameter_table", [])
    var_params = [row for row in param_table if row["term"] == variable]
    base_levels: dict[str, str] = artifact.get("base_levels", {})
    eta_base_all = _compute_base_eta(artifact)

    param_by_level = {str(r["level"]): r for r in var_params}

    # Transform / linear coefficient vectors
    transform_raw = term_info.get("transform") if term_info else None
    transform = TransformSpec.model_validate(transform_raw) if transform_raw else None
    orig_betas = list(term_info.get("orig_betas") or [])
    orig_ses = list(term_info.get("orig_ses") or [])
    bases_meta = list(term_info.get("bases") or [])
    shifts = [float(b["shift"]) for b in bases_meta] if bases_meta else [0.0]
    scales = [float(b["scale"]) for b in bases_meta] if bases_meta else [1.0]
    ref_value = float(term_info["ref_value"]) if term_info and "ref_value" in term_info else (
        float(numeric_scalers[variable]["ref_value"]) if variable in numeric_scalers else None
    )
    cov_block = None
    if variable in term_covariances:
        cov_block = np.asarray(term_covariances[variable], dtype=np.float64)

    # Fallback for simple linear without term_info (older artifacts)
    if is_linear_term and not orig_betas and var_params:
        linear_rows = [r for r in var_params if r["term_type"] == "linear"]
        orig_betas = [float(r["beta"]) for r in linear_rows]
        orig_ses = [float(r["se"]) if r["se"] is not None else None for r in linear_rows]
        shifts = [0.0] * len(orig_betas)
        scales = [1.0] * len(orig_betas)

    from scipy import stats as scipy_stats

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
            if term_type in {"categorical", "ordinal"}:
                p = param_by_level.get(label)
                if p is not None:
                    beta_val = float(p["beta"])
                    se_val = float(p["se"]) if p["se"] is not None else None
                    is_base = bool(p["is_base"])
            elif is_linear_term and x_mean is not None and ref_value is not None and orig_betas:
                beta_val = evaluate_transform_effect(
                    x_mean=x_mean,
                    transform=transform,
                    betas=orig_betas,
                    shifts=shifts,
                    scales=scales,
                    ref_value=ref_value,
                )
                se_val = evaluate_transform_effect_se(
                    x_mean=x_mean,
                    transform=transform,
                    betas=orig_betas,
                    cov=cov_block,
                    shifts=shifts,
                    scales=scales,
                    ref_value=ref_value,
                    se_fallback=orig_ses,
                )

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
        "variable": variable,
        "semantic_type": col_schema.semantic_type,
        "is_numeric": is_numeric,
        "is_modeled": is_modeled,
        "term_type": term_type,
        "base_level": base_levels.get(variable),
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
        "transform": transform_raw,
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
