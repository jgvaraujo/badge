"""GLM fitting pipeline built on Polars + glum (tabmat memory efficiency)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import polars as pl
from glum import GeneralizedLinearRegressor, TweedieDistribution
from scipy import stats

from badge.data.schema import DatasetSchema
from badge.modeling.spec import MissingPolicy, ModelSpec, TermSpec
from badge.modeling.transforms import apply_transform_bases, remap_categorical_levels
from badge.modeling.validator import ValidationIssue, validate_model_spec


def _build_family(spec: ModelSpec) -> str | TweedieDistribution:
    if spec.family == "tweedie":
        return TweedieDistribution(spec.tweedie_power)
    return spec.family


def _quote_col(col: str) -> str:
    """Safely reference any column name inside a formulaic expression."""
    if col.isidentifier():
        return col
    escaped = col.replace("`", "\\`")
    return f"`{escaped}`"


def _resolve_missing_fill(
    series: pl.Series,
    policy: MissingPolicy,
    term_type: str,
) -> tuple[pl.Series, float | str | None]:
    """Apply MissingPolicy and return (filled_series, fill_value_used)."""
    if policy.strategy == "error":
        return series, None

    if term_type in {"categorical", "ordinal"}:
        level = policy.missing_level or "(Missing)"
        if policy.strategy == "impute_constant" and policy.fill_value is not None:
            level = str(policy.fill_value)
        filled = series.cast(pl.String).fill_null(level)
        return filled, level

    raw = series.cast(pl.Float64, strict=False)
    if policy.strategy == "impute_mean":
        fill = float(raw.drop_nulls().mean() or 0.0)
    elif policy.strategy == "impute_constant":
        fill = float(policy.fill_value) if policy.fill_value is not None else 0.0
    else:  # impute_median or level (fallback for numeric)
        fill = float(raw.drop_nulls().median() or 0.0)
    return raw.fill_null(fill), fill


def _choose_base_level(
    levels_series: pl.Series,
    term: TermSpec,
    weight_arr: np.ndarray,
) -> tuple[str, list[str]]:
    """Determine categorical/ordinal level ordering with the base level placed first."""
    lvl_df = pl.DataFrame({"_lvl": levels_series, "_w": weight_arr})
    agg = (
        lvl_df.group_by("_lvl")
        .agg(pl.col("_w").sum().alias("_tot_w"), pl.len().alias("_n"))
        .sort("_tot_w", descending=True)
    )
    levels_by_weight = [str(v) for v in agg["_lvl"].to_list()]
    if not levels_by_weight:
        raise ValueError(f"Column '{term.column}' has no levels.")

    base = term.base_level if term.base_level in levels_by_weight else levels_by_weight[0]
    ordered = [base] + [lvl for lvl in levels_by_weight if lvl != base]
    return base, ordered


def _prepare_design_frame(
    df: pl.DataFrame,
    spec: ModelSpec,
    weight_col: str | None,
) -> tuple[
    pl.DataFrame,
    dict[str, str],
    dict[str, list[str]],
    dict[str, dict[str, float]],
    dict[str, dict[str, Any]],
    str,
]:
    """Build a compact Polars DataFrame ready for glum + formulaic without dummy expansion."""
    design_cols: dict[str, pl.Series] = {}
    base_levels: dict[str, str] = {}
    category_orders: dict[str, list[str]] = {}
    numeric_scalers: dict[str, dict[str, float]] = {}
    term_meta: dict[str, dict[str, Any]] = {}
    formula_parts: list[str] = []

    w_arr = (
        df[weight_col].cast(pl.Float64).to_numpy()
        if weight_col and weight_col in df.columns
        else np.ones(df.height, dtype=np.float64)
    )
    w_sum = float(np.sum(w_arr)) or 1.0

    for term in spec.terms:
        col = term.column
        design_key = term.design_key()
        settings = spec.settings_for(col, term.term_type)
        policy = settings.missing
        transform = term.transform

        if term.term_type in {"categorical", "ordinal"}:
            filled, fill_used = _resolve_missing_fill(df[col], policy, term.term_type)
            raw_levels = [str(v) for v in filled.to_list()]
            mapped = remap_categorical_levels(raw_levels, transform)
            mapped_series = pl.Series(design_key, mapped, dtype=pl.String)
            base, ordered = _choose_base_level(mapped_series, term, w_arr)
            base_levels[design_key] = base
            category_orders[design_key] = ordered
            design_cols[design_key] = mapped_series.cast(pl.Enum(ordered))
            formula_parts.append(_quote_col(design_key))
            term_meta[design_key] = {
                "source_column": col,
                "variant_id": term.variant_id,
                "label": term.label,
                "term_type": term.term_type,
                "transform": transform.model_dump(),
                "missing_fill": fill_used,
                "formula_columns": [design_key],
            }
        else:
            filled, fill_used = _resolve_missing_fill(df[col], policy, "linear")
            x_arr = filled.to_numpy().astype(np.float64)
            bases = apply_transform_bases(x_arr, transform)
            formula_cols: list[str] = []

            for suffix, base_arr in bases:
                design_col = term.formula_column(suffix)
                mean_val = float(np.mean(base_arr))
                std_val = float(np.std(base_arr))
                if std_val <= 1e-12:
                    std_val = 1.0
                ref_val = float(np.sum(base_arr * w_arr) / w_sum)
                scale = std_val if spec.standardize_numeric else 1.0
                shift = mean_val if spec.standardize_numeric else 0.0
                numeric_scalers[design_col] = {
                    "mean": mean_val,
                    "std": std_val,
                    "shift": shift,
                    "scale": scale,
                    "ref_value": ref_val,
                    "median_impute": float(fill_used) if isinstance(fill_used, (int, float)) else 0.0,
                    "standardized": bool(spec.standardize_numeric),
                    "source_column": col,
                    "variant_id": term.variant_id,
                    "base_suffix": suffix,
                }
                out_arr = (base_arr - shift) / scale if spec.standardize_numeric else base_arr
                design_cols[design_col] = pl.Series(design_col, out_arr, dtype=pl.Float64)
                formula_parts.append(_quote_col(design_col))
                formula_cols.append(design_col)

            raw_ref = float(np.sum(x_arr * w_arr) / w_sum)
            term_meta[design_key] = {
                "source_column": col,
                "variant_id": term.variant_id,
                "label": term.label,
                "term_type": term.term_type,
                "transform": transform.model_dump(),
                "missing_fill": fill_used,
                "formula_columns": formula_cols,
                "raw_ref_value": raw_ref,
            }

    for inter in spec.interactions:
        formula_parts.append(f"{_quote_col(inter.left)}:{_quote_col(inter.right)}")

    formula = " + ".join(formula_parts) if formula_parts else "1"
    design_df = (
        pl.DataFrame(design_cols)
        if design_cols
        else pl.DataFrame({"_const": np.ones(df.height)})
    )
    return design_df, base_levels, category_orders, numeric_scalers, term_meta, formula


def _extract_parameter_table(
    df: pl.DataFrame,
    spec: ModelSpec,
    estimator: GeneralizedLinearRegressor,
    se_vec: np.ndarray | None,
    base_levels: dict[str, str],
    category_orders: dict[str, list[str]],
    numeric_scalers: dict[str, dict[str, float]],
    term_meta: dict[str, dict[str, Any]],
    exposure_col: str | None,
) -> list[dict[str, Any]]:
    """Construct Beta Page rows on original scale with SE%, relativities, and 95% CI."""
    resolved_link = spec.resolved_link()
    is_multiplicative = resolved_link in {"log", "logit"}

    feature_names = list(getattr(estimator, "feature_names_", []) or [])
    coefs = np.asarray(estimator.coef_, dtype=np.float64)
    intercept = float(estimator.intercept_)

    intercept_se = float(se_vec[0]) if se_vec is not None and len(se_vec) > 0 else None
    feat_map: dict[str, tuple[float, float | None]] = {}
    for idx, fname in enumerate(feature_names):
        c_val = float(coefs[idx])
        s_val = float(se_vec[idx + 1]) if se_vec is not None and (idx + 1) < len(se_vec) else None
        feat_map[fname] = (c_val, s_val)

    w_series = (
        df[exposure_col].cast(pl.Float64)
        if exposure_col and exposure_col in df.columns
        else pl.Series("_w", [1.0] * df.height)
    )
    total_exposure = float(w_series.sum()) or 1.0

    def _make_row(
        term_name: str,
        level: str,
        term_type: str,
        beta: float,
        se: float | None,
        exposure: float,
        n_obs: int,
        is_base: bool,
        scale_note: str = "",
        variant_id: str = "basic",
        label: str = "",
        source_column: str = "",
    ) -> dict[str, Any]:
        z = 1.959963984540054
        if is_base:
            rel = 1.0 if is_multiplicative else 0.0
            ci_lo = rel
            ci_hi = rel
            se_pct = 0.0
            p_val = None
        else:
            rel = math.exp(beta) if is_multiplicative else beta
            if se is not None and math.isfinite(se):
                ci_lo = math.exp(beta - z * se) if is_multiplicative else beta - z * se
                ci_hi = math.exp(beta + z * se) if is_multiplicative else beta + z * se
                se_pct = (100.0 * se / abs(beta)) if abs(beta) > 1e-12 else None
                z_stat = abs(beta / se) if se > 1e-12 else 0.0
                p_val = float(2.0 * (1.0 - stats.norm.cdf(z_stat)))
            else:
                ci_lo = None
                ci_hi = None
                se_pct = None
                p_val = None

        return {
            "term": term_name,
            "level": level,
            "term_type": term_type,
            "is_base": is_base,
            "beta": round(beta, 6),
            "se": round(se, 6) if se is not None and math.isfinite(se) else None,
            "se_pct": round(se_pct, 2) if se_pct is not None and math.isfinite(se_pct) else None,
            "p_value": round(p_val, 6) if p_val is not None and math.isfinite(p_val) else None,
            "relativity": round(rel, 6) if math.isfinite(rel) else None,
            "ci_low": round(ci_lo, 6) if ci_lo is not None and math.isfinite(ci_lo) else None,
            "ci_high": round(ci_hi, 6) if ci_hi is not None and math.isfinite(ci_hi) else None,
            "exposure": round(exposure, 4),
            "exposure_pct": round(100.0 * exposure / total_exposure, 2),
            "n_obs": int(n_obs),
            "scale_note": scale_note,
            "variant_id": variant_id,
            "label": label or term_name,
            "source_column": source_column or term_name,
        }

    rows: list[dict[str, Any]] = [
        _make_row(
            term_name="(Intercept)",
            level="(Base)",
            term_type="intercept",
            beta=intercept,
            se=intercept_se,
            exposure=total_exposure,
            n_obs=df.height,
            is_base=False,
        )
    ]

    for term in spec.terms:
        design_key = term.design_key()
        meta = term_meta.get(design_key, {})
        display_name = term.label if term.variant_id != "basic" else term.column
        if term.variant_id != "basic":
            display_name = f"{term.column} [{term.label}]"

        if term.term_type in {"categorical", "ordinal"}:
            base = base_levels[design_key]
            ordered = category_orders[design_key]
            # Rebuild mapped levels for exposure stats
            settings = spec.settings_for(term.column, term.term_type)
            filled, _ = _resolve_missing_fill(df[term.column], settings.missing, term.term_type)
            mapped = remap_categorical_levels([str(v) for v in filled.to_list()], term.transform)
            agg = (
                pl.DataFrame({"_lvl": mapped, "_w": w_series})
                .group_by("_lvl")
                .agg(pl.col("_w").sum().alias("_exp"), pl.len().alias("_n"))
            )
            stats_by_lvl = {
                str(r["_lvl"]): (float(r["_exp"]), int(r["_n"]))
                for r in agg.iter_rows(named=True)
            }
            for lvl in ordered:
                exp_v, n_v = stats_by_lvl.get(lvl, (0.0, 0))
                if lvl == base:
                    rows.append(
                        _make_row(
                            display_name,
                            lvl,
                            term.term_type,
                            0.0,
                            0.0,
                            exp_v,
                            n_v,
                            is_base=True,
                            variant_id=term.variant_id,
                            label=term.label,
                            source_column=term.column,
                        )
                    )
                else:
                    candidates = [
                        f"{design_key}[{lvl}]",
                        f"{_quote_col(design_key)}[{lvl}]",
                        f"{design_key}[T.{lvl}]",
                        f"{_quote_col(design_key)}[T.{lvl}]",
                    ]
                    matched = next((feat_map[c] for c in candidates if c in feat_map), (0.0, None))
                    rows.append(
                        _make_row(
                            display_name,
                            lvl,
                            term.term_type,
                            matched[0],
                            matched[1],
                            exp_v,
                            n_v,
                            is_base=False,
                            variant_id=term.variant_id,
                            label=term.label,
                            source_column=term.column,
                        )
                    )
        else:
            formula_cols = meta.get("formula_columns") or [design_key]
            # Single-base: report slope on original transform scale
            # Multi-base (poly): one row per power
            for design_col in formula_cols:
                scaler = numeric_scalers[design_col]
                scale = scaler["scale"]
                candidates = [design_col, _quote_col(design_col)]
                beta_fit, se_fit = next(
                    (feat_map[c] for c in candidates if c in feat_map), (0.0, None)
                )
                beta_orig = beta_fit / scale
                se_orig = (se_fit / scale) if se_fit is not None else None
                suffix = scaler.get("base_suffix") or ""
                level = f"(Slope {suffix})" if suffix else "(Slope)"
                note = (
                    "per +1 original unit (standardized internally)"
                    if scaler["standardized"]
                    else "per +1 original unit"
                )
                rows.append(
                    _make_row(
                        display_name,
                        level,
                        term.term_type,
                        beta_orig,
                        se_orig,
                        total_exposure,
                        df.height,
                        is_base=False,
                        scale_note=note,
                        variant_id=term.variant_id,
                        label=term.label,
                        source_column=term.column,
                    )
                )

    return rows


def fit_glm_model(
    df: pl.DataFrame,
    schema: DatasetSchema,
    spec: ModelSpec,
) -> tuple[dict[str, Any], dict[str, Any], pl.DataFrame, list[ValidationIssue], float]:
    """Validate and fit a GLM with glum on a Polars DataFrame.

    Returns:
        (metrics, artifact_dict, predictions_df, warnings, fit_time_ms)
    """
    issues = validate_model_spec(df, schema, spec)
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        msg = "; ".join(e.message for e in errors)
        raise ValueError(f"Pre-fit validation failed: {msg}")

    t0 = time.perf_counter()
    resolved_link = spec.resolved_link()
    family = _build_family(spec)

    y = df[spec.target].cast(pl.Float64).to_numpy()
    offset: np.ndarray | None = None
    sample_weight: np.ndarray | None = None

    if spec.exposure:
        exp_arr = df[spec.exposure].cast(pl.Float64).to_numpy()
        if resolved_link == "log":
            offset = np.log(exp_arr)
        else:
            sample_weight = exp_arr

    if spec.weight:
        w_arr = df[spec.weight].cast(pl.Float64).to_numpy()
        sample_weight = w_arr if sample_weight is None else sample_weight * w_arr

    exposure_for_weighting = spec.exposure or spec.weight
    design_df, base_levels, category_orders, numeric_scalers, term_meta, formula = _prepare_design_frame(
        df, spec, exposure_for_weighting
    )

    # Optional covariance submatrices for poly terms (original scale)
    poly_cov: dict[str, list[list[float]]] = {}

    if spec.terms or spec.interactions:
        estimator = GeneralizedLinearRegressor(
            family=family,
            link=resolved_link,
            formula=formula,
            drop_first=True,
            fit_intercept=True,
            alpha=spec.alpha,
            l1_ratio=spec.l1_ratio,
            robust=spec.robust_se,
        )
        estimator.fit(design_df, y=y, sample_weight=sample_weight, offset=offset)
        mu = np.asarray(estimator.predict(design_df, offset=offset), dtype=np.float64)
        lp = np.asarray(estimator.linear_predictor(design_df, offset=offset), dtype=np.float64)
        try:
            se_vec = np.asarray(
                estimator.std_errors(
                    design_df,
                    y=y,
                    sample_weight=sample_weight,
                    offset=offset,
                    robust=spec.robust_se,
                ),
                dtype=np.float64,
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            se_vec = None
            issues.append(
                ValidationIssue(
                    severity="warning",
                    column=None,
                    code="se_unavailable",
                    message=f"Standard errors could not be computed cleanly ({exc}).",
                )
            )

        # Store original-scale covariance for multi-base (poly) terms when available
        try:
            cov_fit = np.asarray(
                estimator.covariance_matrix(
                    design_df,
                    y=y,
                    sample_weight=sample_weight,
                    offset=offset,
                    robust=spec.robust_se,
                ),
                dtype=np.float64,
            )
            feature_names = list(getattr(estimator, "feature_names_", []) or [])
            # cov_fit includes intercept at [0,0]; features start at index 1
            for term in spec.terms:
                if term.term_type != "linear":
                    continue
                design_key = term.design_key()
                meta = term_meta.get(design_key, {})
                formula_cols = meta.get("formula_columns") or []
                if len(formula_cols) < 2:
                    continue
                idxs: list[int] = []
                scales: list[float] = []
                ok = True
                for fc in formula_cols:
                    if fc not in feature_names:
                        ok = False
                        break
                    idxs.append(feature_names.index(fc) + 1)  # +1 for intercept
                    scales.append(float(numeric_scalers[fc]["scale"]))
                if not ok or cov_fit.shape[0] <= max(idxs):
                    continue
                sub = cov_fit[np.ix_(idxs, idxs)].copy()
                for i, si in enumerate(scales):
                    for j, sj in enumerate(scales):
                        sub[i, j] = sub[i, j] / (si * sj)
                poly_cov[design_key] = sub.tolist()
        except (ValueError, RuntimeError, AttributeError, np.linalg.LinAlgError):
            pass
    else:
        X_const = np.ones((df.height, 1), dtype=np.float64)
        estimator = GeneralizedLinearRegressor(
            family=family,
            link=resolved_link,
            fit_intercept=False,
            alpha=0.0,
        )
        estimator.fit(X_const, y=y, sample_weight=sample_weight, offset=offset)
        mu = np.asarray(estimator.predict(X_const, offset=offset), dtype=np.float64)
        lp = np.asarray(estimator.linear_predictor(X_const, offset=offset), dtype=np.float64)
        estimator.intercept_ = float(estimator.coef_[0])
        estimator.coef_ = np.array([], dtype=np.float64)
        estimator.feature_names_ = []
        se_vec = None

    fam_inst = estimator._family_instance
    deviance = float(fam_inst.deviance(y, mu, sample_weight=sample_weight))

    X_null = np.ones((df.height, 1), dtype=np.float64)
    null_est = GeneralizedLinearRegressor(
        family=family, link=resolved_link, fit_intercept=False, alpha=0.0
    )
    null_est.fit(X_null, y=y, sample_weight=sample_weight, offset=offset)
    mu_null = np.asarray(null_est.predict(X_null, offset=offset), dtype=np.float64)
    null_deviance = float(fam_inst.deviance(y, mu_null, sample_weight=sample_weight))
    dev_explained = (
        100.0 * (1.0 - deviance / null_deviance) if null_deviance > 1e-12 else 0.0
    )

    n_obs = df.height
    n_params = 1 + len(getattr(estimator, "coef_", []))

    log_lik: float | None = None
    aic: float | None = None
    bic: float | None = None
    try:
        ll = float(fam_inst.log_likelihood(y, mu, sample_weight=sample_weight))
        if math.isfinite(ll):
            log_lik = round(ll, 4)
            aic = round(2.0 * n_params - 2.0 * ll, 4)
            bic = round(math.log(max(n_obs, 1)) * n_params - 2.0 * ll, 4)
    except (NotImplementedError, ValueError, ZeroDivisionError):
        log_lik = None

    dof = max(n_obs - n_params, 1)
    try:
        var_mu = np.asarray(fam_inst.variance(mu), dtype=np.float64)
        w_eff = sample_weight if sample_weight is not None else np.ones(n_obs)
        pearson_chi2 = float(np.sum(w_eff * ((y - mu) ** 2) / np.maximum(var_mu, 1e-12)))
        dispersion = round(pearson_chi2 / dof, 6)
    except (ValueError, FloatingPointError, ZeroDivisionError):
        dispersion = None

    exp_sum = (
        float(df[spec.exposure].cast(pl.Float64).sum())
        if spec.exposure
        else float(n_obs)
    )
    y_sum = float(np.sum(y))
    mu_sum = float(np.sum(mu))

    parameter_table = _extract_parameter_table(
        df=df,
        spec=spec,
        estimator=estimator,
        se_vec=se_vec,
        base_levels=base_levels,
        category_orders=category_orders,
        numeric_scalers=numeric_scalers,
        term_meta=term_meta,
        exposure_col=exposure_for_weighting,
    )

    fit_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    metrics = {
        "n_obs": n_obs,
        "n_params": n_params,
        "deviance": round(deviance, 4),
        "null_deviance": round(null_deviance, 4),
        "deviance_explained_pct": round(dev_explained, 3),
        "log_likelihood": log_lik,
        "aic": aic,
        "bic": bic,
        "dispersion": dispersion,
        "total_exposure": round(exp_sum, 4),
        "observed_mean": round(y_sum / max(exp_sum, 1e-12), 6),
        "fitted_mean": round(mu_sum / max(exp_sum, 1e-12), 6),
        "actual_to_expected": round(y_sum / max(mu_sum, 1e-12), 6),
        "converged": bool(getattr(estimator, "n_iter_", 1) < getattr(estimator, "max_iter", 100)),
        "n_iter": int(getattr(estimator, "n_iter_", 0)),
    }

    artifact = {
        "estimator": estimator,
        "spec": spec.model_dump(),
        "resolved_link": resolved_link,
        "base_levels": base_levels,
        "category_orders": category_orders,
        "numeric_scalers": numeric_scalers,
        "term_meta": term_meta,
        "poly_cov": poly_cov,
        "parameter_table": parameter_table,
    }

    predictions = pl.DataFrame(
        {
            "fitted_mu": pl.Series("fitted_mu", mu, dtype=pl.Float64),
            "linear_pred": pl.Series("linear_pred", lp, dtype=pl.Float64),
            "offset_val": pl.Series(
                "offset_val",
                offset if offset is not None else np.zeros(n_obs, dtype=np.float64),
                dtype=pl.Float64,
            ),
        }
    )

    return metrics, artifact, predictions, issues, fit_time_ms
