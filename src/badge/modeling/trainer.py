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
from badge.modeling.spec import ModelSpec, TermSpec
from badge.modeling.transforms import apply_transform_bases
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


def _choose_base_level(
    df: pl.DataFrame,
    term: TermSpec,
    weight_col: str | None,
) -> tuple[str, list[str]]:
    """Determine categorical/ordinal level ordering with the base level placed first.

    Defaults to the highest-exposure level so that standard errors
    are anchored on the most credible segment rather than an arbitrary rare level.
    """
    lvl_expr = pl.col(term.column).cast(pl.String).fill_null("(Missing)").alias("_lvl")
    w_expr = (
        pl.col(weight_col).cast(pl.Float64).alias("_w")
        if weight_col and weight_col in df.columns
        else pl.lit(1.0).alias("_w")
    )
    agg = (
        df.select(lvl_expr, w_expr)
        .group_by("_lvl")
        .agg(pl.col("_w").sum().alias("_tot_w"), pl.len().alias("_n"))
        .sort("_tot_w", descending=True)
    )
    levels_by_weight = [str(v) for v in agg["_lvl"].to_list()]
    if not levels_by_weight:
        raise ValueError(f"Column '{term.column}' has no levels.")

    base = term.base_level if term.base_level in levels_by_weight else levels_by_weight[0]
    ordered = [base] + [lvl for lvl in levels_by_weight if lvl != base]
    return base, ordered


def _to_numeric_array(series: pl.Series) -> np.ndarray:
    return series.cast(pl.Float64, strict=False).to_numpy()


def _prepare_design_frame(
    df: pl.DataFrame,
    spec: ModelSpec,
    weight_col: str | None,
) -> tuple[
    pl.DataFrame,
    dict[str, str],
    dict[str, list[str]],
    dict[str, dict[str, Any]],
    str,
]:
    """Build a compact Polars DataFrame ready for glum + formulaic without dummy expansion."""
    select_exprs: list[pl.Expr] = []
    base_levels: dict[str, str] = {}
    category_orders: dict[str, list[str]] = {}
    term_info: dict[str, dict[str, Any]] = {}
    formula_parts: list[str] = []

    w_arr = (
        df[weight_col].cast(pl.Float64).to_numpy()
        if weight_col and weight_col in df.columns
        else np.ones(df.height, dtype=np.float64)
    )
    w_sum = float(np.sum(w_arr)) or 1.0

    for term in spec.terms:
        col = term.column
        if term.term_type in {"categorical", "ordinal"}:
            base, ordered = _choose_base_level(df, term, weight_col)
            base_levels[col] = base
            category_orders[col] = ordered
            select_exprs.append(
                pl.col(col)
                .cast(pl.String)
                .fill_null("(Missing)")
                .cast(pl.Enum(ordered))
                .alias(col)
            )
            formula_parts.append(_quote_col(col))
            term_info[col] = {
                "term_type": term.term_type,
                "transform": None,
                "bases": [],
            }
        else:
            raw_series = pl.Series(col, _to_numeric_array(df[col]))
            median_val = float(raw_series.drop_nulls().median() or 0.0)
            filled = raw_series.fill_null(median_val).to_numpy().astype(np.float64)
            ref_val = float(np.sum(filled * w_arr) / w_sum)

            transform = term.transform if term.transform and term.transform.is_active() else None
            bases = apply_transform_bases(filled, transform)
            ref_bases = apply_transform_bases(np.array([ref_val], dtype=np.float64), transform)
            ref_by_suffix = {suffix: float(arr[0]) for suffix, arr in ref_bases}
            base_meta: list[dict[str, Any]] = []

            for suffix, base_arr in bases:
                design_name = f"{col}__{suffix}" if suffix else col
                mean_val = float(np.mean(base_arr))
                std_val = float(np.std(base_arr))
                if std_val <= 1e-12:
                    std_val = 1.0
                scale = std_val if spec.standardize_numeric else 1.0
                shift = mean_val if spec.standardize_numeric else 0.0
                ref_base = ref_by_suffix[suffix]

                design_vals = (base_arr - shift) / scale if spec.standardize_numeric else base_arr

                select_exprs.append(pl.Series(design_name, design_vals).alias(design_name))
                formula_parts.append(_quote_col(design_name))
                base_meta.append(
                    {
                        "design_name": design_name,
                        "suffix": suffix,
                        "mean": mean_val,
                        "std": std_val,
                        "shift": shift,
                        "scale": scale,
                        "ref_base": ref_base,
                    }
                )

            term_info[col] = {
                "term_type": "linear",
                "transform": transform.model_dump() if transform else {"kind": "none"},
                "ref_value": ref_val,
                "median_impute": median_val,
                "standardized": bool(spec.standardize_numeric),
                "bases": base_meta,
            }

    for inter in spec.interactions:
        formula_parts.append(f"{_quote_col(inter.left)}:{_quote_col(inter.right)}")

    formula = " + ".join(formula_parts) if formula_parts else "1"
    design_df = (
        df.select(select_exprs) if select_exprs else pl.DataFrame({"_const": np.ones(df.height)})
    )
    return design_df, base_levels, category_orders, term_info, formula


def _extract_parameter_table(
    df: pl.DataFrame,
    spec: ModelSpec,
    estimator: GeneralizedLinearRegressor,
    se_vec: np.ndarray | None,
    base_levels: dict[str, str],
    category_orders: dict[str, list[str]],
    term_info: dict[str, dict[str, Any]],
    exposure_col: str | None,
    cov_matrix: np.ndarray | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct Beta Page rows on original scale with SE%, relativities, and confidence intervals."""
    resolved_link = spec.resolved_link()
    is_multiplicative = resolved_link in {"log", "logit"}

    feature_names = list(getattr(estimator, "feature_names_", []) or [])
    coefs = np.asarray(estimator.coef_, dtype=np.float64)
    intercept = float(estimator.intercept_)

    intercept_se = float(se_vec[0]) if se_vec is not None and len(se_vec) > 0 else None
    feat_map: dict[str, tuple[float, float | None, int]] = {}
    for idx, fname in enumerate(feature_names):
        c_val = float(coefs[idx])
        s_val = float(se_vec[idx + 1]) if se_vec is not None and (idx + 1) < len(se_vec) else None
        feat_map[fname] = (c_val, s_val, idx)

    w_series = (
        df[exposure_col].cast(pl.Float64)
        if exposure_col and exposure_col in df.columns
        else pl.Series("_w", [1.0] * df.height)
    )
    total_exposure = float(w_series.sum()) or 1.0

    # Store original-scale covariance blocks per linear term for One-Way SE
    term_covariances: dict[str, list[list[float]]] = {}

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
        col = term.column
        if term.term_type in {"categorical", "ordinal"}:
            base = base_levels[col]
            ordered = category_orders[col]
            agg = (
                pl.DataFrame(
                    {
                        "_lvl": df[col].cast(pl.String).fill_null("(Missing)"),
                        "_w": w_series,
                    }
                )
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
                        _make_row(col, lvl, term.term_type, 0.0, 0.0, exp_v, n_v, is_base=True)
                    )
                else:
                    candidates = [
                        f"{col}[{lvl}]",
                        f"{_quote_col(col)}[{lvl}]",
                        f"{col}[T.{lvl}]",
                        f"{_quote_col(col)}[T.{lvl}]",
                    ]
                    matched = next(
                        (feat_map[c] for c in candidates if c in feat_map),
                        (0.0, None, -1),
                    )
                    rows.append(
                        _make_row(
                            col, lvl, term.term_type, matched[0], matched[1], exp_v, n_v, is_base=False
                        )
                    )
        else:
            info = term_info[col]
            bases = info["bases"]
            transform = info.get("transform") or {"kind": "none"}
            fit_idxs: list[int] = []
            scales: list[float] = []
            orig_betas: list[float] = []
            orig_ses: list[float | None] = []

            for bmeta in bases:
                design_name = bmeta["design_name"]
                scale = float(bmeta["scale"])
                candidates = [design_name, _quote_col(design_name)]
                beta_fit, se_fit, fit_idx = next(
                    (feat_map[c] for c in candidates if c in feat_map),
                    (0.0, None, -1),
                )
                beta_orig = beta_fit / scale
                se_orig = (se_fit / scale) if se_fit is not None else None
                suffix = bmeta["suffix"] or "linear"
                note = (
                    f"{transform.get('kind', 'none')} · per +1 original unit"
                    + (" (standardized internally)" if info["standardized"] else "")
                )
                level_label = f"({suffix})" if suffix != "linear" else "(Slope)"
                rows.append(
                    _make_row(
                        col,
                        level_label,
                        "linear",
                        beta_orig,
                        se_orig,
                        total_exposure,
                        df.height,
                        is_base=False,
                        scale_note=note,
                    )
                )
                fit_idxs.append(fit_idx)
                scales.append(scale)
                orig_betas.append(beta_orig)
                orig_ses.append(se_orig)

            # Build original-scale covariance block: Cov_orig[i,j] = Cov_fit[i,j] / (s_i * s_j)
            if cov_matrix is not None and all(i >= 0 for i in fit_idxs):
                # cov_matrix includes intercept at [0,0]; feature i is at index i+1
                n_b = len(fit_idxs)
                block = np.zeros((n_b, n_b), dtype=np.float64)
                for i in range(n_b):
                    for j in range(n_b):
                        block[i, j] = (
                            float(cov_matrix[fit_idxs[i] + 1, fit_idxs[j] + 1])
                            / (scales[i] * scales[j])
                        )
                term_covariances[col] = block.tolist()

            # Enrich term_info for diagnostics
            info["orig_betas"] = orig_betas
            info["orig_ses"] = orig_ses

    return rows, term_covariances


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
    design_df, base_levels, category_orders, term_info, formula = _prepare_design_frame(
        df, spec, exposure_for_weighting
    )

    cov_matrix: np.ndarray | None = None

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
        try:
            cov_matrix = np.asarray(
                estimator.covariance_matrix(
                    design_df,
                    y=y,
                    sample_weight=sample_weight,
                    offset=offset,
                    robust=spec.robust_se,
                ),
                dtype=np.float64,
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError, AttributeError):
            cov_matrix = None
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

    parameter_table, term_covariances = _extract_parameter_table(
        df=df,
        spec=spec,
        estimator=estimator,
        se_vec=se_vec,
        base_levels=base_levels,
        category_orders=category_orders,
        term_info=term_info,
        exposure_col=exposure_for_weighting,
        cov_matrix=cov_matrix,
    )

    fit_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Backward-compatible numeric_scalers view for simple linear terms
    numeric_scalers: dict[str, dict[str, float]] = {}
    for col, info in term_info.items():
        if info.get("term_type") != "linear":
            continue
        bases = info.get("bases") or []
        if len(bases) == 1:
            b0 = bases[0]
            numeric_scalers[col] = {
                "mean": float(b0["mean"]),
                "std": float(b0["std"]),
                "shift": float(b0["shift"]),
                "scale": float(b0["scale"]),
                "ref_value": float(info["ref_value"]),
                "median_impute": float(info["median_impute"]),
                "standardized": bool(info["standardized"]),
            }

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
        "term_info": term_info,
        "term_covariances": term_covariances,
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
