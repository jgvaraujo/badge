"""Pre-fit actuarial and numerical validation checks for GLM modeling."""

from __future__ import annotations

from typing import Literal

import polars as pl
from pydantic import BaseModel

from badge.data.profiler import column_can_be_linear
from badge.data.schema import DatasetSchema
from badge.modeling.spec import ModelSpec
from badge.modeling.transforms import check_transform_domain


class ValidationIssue(BaseModel):
    severity: Literal["error", "warning"]
    column: str | None = None
    code: str
    message: str


def validate_model_spec(
    df: pl.DataFrame,
    schema: DatasetSchema,
    spec: ModelSpec,
) -> list[ValidationIssue]:
    """Run domain, numerical, and actuarial health checks before fitting a GLM."""
    issues: list[ValidationIssue] = []
    available = set(df.columns)

    # 1. Presence checks
    if spec.target not in available:
        issues.append(
            ValidationIssue(
                severity="error",
                column=spec.target,
                code="missing_target",
                message=f"Target column '{spec.target}' does not exist in dataset.",
            )
        )
        return issues

    if spec.exposure and spec.exposure not in available:
        issues.append(
            ValidationIssue(
                severity="error",
                column=spec.exposure,
                code="missing_exposure",
                message=f"Exposure column '{spec.exposure}' does not exist in dataset.",
            )
        )

    if spec.weight and spec.weight not in available:
        issues.append(
            ValidationIssue(
                severity="error",
                column=spec.weight,
                code="missing_weight",
                message=f"Weight column '{spec.weight}' does not exist in dataset.",
            )
        )

    seen_terms: set[str] = set()
    for term in spec.terms:
        if term.column not in available:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=term.column,
                    code="missing_term",
                    message=f"Predictor column '{term.column}' does not exist in dataset.",
                )
            )
        elif term.column in {spec.target, spec.exposure, spec.weight}:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=term.column,
                    code="role_conflict",
                    message=f"Column '{term.column}' cannot be both a predictor and target/exposure/weight.",
                )
            )
        if term.column in seen_terms:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=term.column,
                    code="duplicate_term",
                    message=f"Column '{term.column}' is listed more than once in terms.",
                )
            )
        seen_terms.add(term.column)

    if any(i.severity == "error" for i in issues):
        return issues

    # 2. Target domain checks
    y = df[spec.target].cast(pl.Float64)
    y_nulls = int(y.null_count())
    if y_nulls > 0:
        issues.append(
            ValidationIssue(
                severity="error",
                column=spec.target,
                code="target_nulls",
                message=f"Target '{spec.target}' contains {y_nulls} null values.",
            )
        )
    else:
        y_min = float(y.min())
        y_max = float(y.max())
        if spec.family in {"poisson", "tweedie"} and y_min < 0:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=spec.target,
                    code="target_negative",
                    message=f"Family '{spec.family}' requires non-negative target values (min={y_min:.4g}).",
                )
            )
        elif spec.family == "gamma" and y_min <= 0:
            n_nonpos = int((y <= 0).sum())
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=spec.target,
                    code="gamma_non_positive",
                    message=(
                        f"Gamma family requires strictly positive target values ({n_nonpos} rows <= 0). "
                        "Use Tweedie for pure premium with zeros, or filter to claims > 0 for severity."
                    ),
                )
            )
        elif spec.family == "binomial" and (y_min < 0 or y_max > 1):
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=spec.target,
                    code="binomial_out_of_range",
                    message=f"Binomial family requires target in [0, 1] (found [{y_min:.4g}, {y_max:.4g}]).",
                )
            )

    # 3. Exposure & weight checks
    resolved_link = spec.resolved_link()
    if spec.exposure:
        exp = df[spec.exposure].cast(pl.Float64)
        exp_nulls = int(exp.null_count())
        if exp_nulls > 0:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=spec.exposure,
                    code="exposure_nulls",
                    message=f"Exposure '{spec.exposure}' contains {exp_nulls} null values.",
                )
            )
        else:
            n_nonpos = int((exp <= 0).sum())
            if n_nonpos > 0:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        column=spec.exposure,
                        code="exposure_non_positive",
                        message=f"Exposure '{spec.exposure}' must be strictly positive ({n_nonpos} rows <= 0).",
                    )
                )
        if resolved_link != "log":
            issues.append(
                ValidationIssue(
                    severity="warning",
                    column=spec.exposure,
                    code="exposure_non_log_link",
                    message=(
                        f"Exposure offset log({spec.exposure}) is standard for log link; "
                        f"with '{resolved_link}' link it will be used as observation weight instead."
                    ),
                )
            )

    if spec.weight:
        w = df[spec.weight].cast(pl.Float64)
        w_nulls = int(w.null_count())
        if w_nulls > 0:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=spec.weight,
                    code="weight_nulls",
                    message=f"Weight '{spec.weight}' contains {w_nulls} null values.",
                )
            )
        elif int((w < 0).sum()) > 0:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=spec.weight,
                    code="weight_negative",
                    message=f"Weight '{spec.weight}' contains negative values.",
                )
            )

    # 4. Predictor quality & actuarial thin-level checks
    if not spec.terms:
        issues.append(
            ValidationIssue(
                severity="warning",
                column=None,
                code="intercept_only",
                message="No predictors selected — an intercept-only (null) model will be fitted.",
            )
        )

    weight_series = (
        df[spec.exposure].cast(pl.Float64)
        if spec.exposure and spec.exposure in available and df[spec.exposure].null_count() == 0
        else pl.Series("_w", [1.0] * df.height)
    )
    total_w = float(weight_series.sum()) or 1.0

    for term in spec.terms:
        col = df[term.column]
        n_null = int(col.null_count())
        n_unique = int(col.drop_nulls().n_unique())
        col_meta = schema.columns_by_name().get(term.column)
        can_linear = (
            col_meta.can_be_linear if col_meta is not None else column_can_be_linear(col)
        )

        if term.term_type == "linear" and not can_linear:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=term.column,
                    code="non_numeric_linear",
                    message=(
                        f"Column '{term.column}' cannot be treated as linear — "
                        "values are not fully numeric."
                    ),
                )
            )
            continue

        if (
            term.term_type == "linear"
            and term.transform is not None
            and term.transform.is_active()
        ):
            x_arr = col.cast(pl.Float64, strict=False).drop_nulls().to_numpy()
            domain_err = check_transform_domain(
                term.transform.kind,
                x_arr,
                expression=term.transform.expression,
            )
            if domain_err:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        column=term.column,
                        code="invalid_transform",
                        message=f"Transform on '{term.column}': {domain_err}",
                    )
                )

        if n_unique <= 1:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=term.column,
                    code="constant_predictor",
                    message=f"Predictor '{term.column}' has only {n_unique} unique non-null value.",
                )
            )
            continue

        if n_null > 0:
            handling = (
                "grouped into '(Missing)' level"
                if term.term_type in {"categorical", "ordinal"}
                else "imputed with column median during fit"
            )
            issues.append(
                ValidationIssue(
                    severity="warning",
                    column=term.column,
                    code="predictor_nulls",
                    message=f"Predictor '{term.column}' has {n_null} nulls ({handling}).",
                )
            )

        if term.term_type in {"categorical", "ordinal"}:
            if n_unique > 50:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        column=term.column,
                        code="high_cardinality",
                        message=f"Factor '{term.column}' has {n_unique} levels; consider grouping rare levels.",
                    )
                )

            # Check thin exposure levels
            lvl_df = (
                pl.DataFrame(
                    {
                        "lvl": col.cast(pl.String).fill_null("(Missing)"),
                        "w": weight_series,
                    }
                )
                .group_by("lvl")
                .agg(pl.len().alias("n"), pl.col("w").sum().alias("w"))
            )
            thin = lvl_df.filter((pl.col("n") < 30) | (pl.col("w") / total_w < 0.005))
            if thin.height > 0:
                sample_lvls = ", ".join(str(v) for v in thin["lvl"].head(3).to_list())
                suffix = "..." if thin.height > 3 else ""
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        column=term.column,
                        code="thin_levels",
                        message=(
                            f"Factor '{term.column}' has {thin.height} thin level(s) "
                            f"({sample_lvls}{suffix}) with <30 rows or <0.5% exposure; expect wide SEs."
                        ),
                    )
                )

    if spec.alpha > 0:
        issues.append(
            ValidationIssue(
                severity="warning",
                column=None,
                code="regularized_se",
                message="Regularization (alpha > 0) enabled: standard errors are approximate.",
            )
        )

    return issues
