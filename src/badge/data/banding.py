"""Display-only banding engine in Polars.

Banding never alters the raw Parquet dataset or the values used during GLM fitting;
it is computed on the fly purely for one-way/group chart visualization and inspection.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from badge.data.schema import ColumnSchema, DisplayBandingSpec


def _format_num(value: float, is_integer: bool) -> str:
    if is_integer and abs(value - round(value)) < 1e-6:
        return f"{round(value):,}"
    abs_v = abs(value)
    if abs_v >= 10_000:
        return f"{value:,.0f}"
    if abs_v >= 100:
        return f"{value:,.1f}"
    if abs_v >= 1:
        return f"{value:.2f}"
    return f"{value:.4g}"


def compute_numeric_cuts(
    df: pl.DataFrame,
    column: str,
    spec: DisplayBandingSpec,
    weight_col: str | None = None,
) -> list[float]:
    """Compute strictly increasing interior cut points on original numeric scale."""
    valid = df.select(
        [pl.col(column).cast(pl.Float64).alias("x")]
        + ([pl.col(weight_col).cast(pl.Float64).alias("w")] if weight_col else [])
    ).drop_nulls(subset=["x"])

    if valid.height == 0:
        return []

    x_min = float(valid["x"].min())
    x_max = float(valid["x"].max())
    if x_min == x_max:
        return []

    if spec.strategy == "custom" and spec.custom_cuts:
        interior = sorted({float(c) for c in spec.custom_cuts if x_min < float(c) < x_max})
        return interior

    n_bins = max(2, min(int(spec.n_bins), 50))

    if spec.strategy == "equal_width":
        edges = np.linspace(x_min, x_max, n_bins + 1)[1:-1]
        return sorted({float(e) for e in edges if x_min < float(e) < x_max})

    if spec.strategy == "exposure_quantile" and weight_col and "w" in valid.columns:
        sorted_df = (
            valid.with_columns(pl.col("w").fill_null(0.0).clip(lower_bound=0.0))
            .sort("x")
            .with_columns(pl.col("w").cum_sum().alias("_cum_w"))
        )
        total_w = float(sorted_df["_cum_w"][-1])
        if total_w > 0:
            x_arr = sorted_df["x"].to_numpy()
            cw_arr = sorted_df["_cum_w"].to_numpy() / total_w
            targets = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
            idx = np.searchsorted(cw_arr, targets, side="left")
            idx = np.clip(idx, 0, len(x_arr) - 1)
            cuts = [float(x_arr[i]) for i in idx]
            return sorted({c for c in cuts if x_min < c < x_max})

    # Default / fallback: unweighted empirical quantiles
    probs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    x_arr = valid["x"].to_numpy()
    cuts = [float(q) for q in np.quantile(x_arr, probs)]
    return sorted({c for c in cuts if x_min < c < x_max})


def assign_display_bands(
    df: pl.DataFrame,
    col_schema: ColumnSchema,
    spec_override: DisplayBandingSpec | None = None,
    weight_col: str | None = None,
) -> tuple[pl.DataFrame, list[str], list[float]]:
    """Attach `_band_idx` (Int32) and `_band_label` (String) columns for display.

    Returns:
        (df_with_bands, ordered_labels, interior_cuts)
    """
    col = col_schema.name

    # Categorical or Ordinal: preserve natural or user-defined ordering
    if col_schema.semantic_type in {"categorical", "ordinal"}:
        str_col = pl.col(col).cast(pl.String).fill_null("(Missing)")
        present = df.select(str_col.alias("_v"))["_v"].unique().to_list()

        if col_schema.semantic_type == "ordinal" and col_schema.ordinal_order:
            ordered = [lvl for lvl in col_schema.ordinal_order if lvl in present]
            extras = sorted([lvl for lvl in present if lvl not in ordered and lvl != "(Missing)"])
            ordered.extend(extras)
            if "(Missing)" in present and "(Missing)" not in ordered:
                ordered.append("(Missing)")
        else:
            non_missing = [lvl for lvl in present if lvl != "(Missing)"]
            if weight_col and weight_col in df.columns:
                w_df = (
                    df.select(str_col.alias("_v"), pl.col(weight_col).cast(pl.Float64).alias("_w"))
                    .group_by("_v")
                    .agg(pl.col("_w").sum().alias("_tot_w"))
                    .sort("_tot_w", descending=True)
                )
                ordered = [str(v) for v in w_df["_v"].to_list() if str(v) != "(Missing)"]
            else:
                ordered = sorted(non_missing)
            if "(Missing)" in present:
                ordered.append("(Missing)")

        mapping = {label: idx for idx, label in enumerate(ordered)}
        out = df.with_columns(
            str_col.alias("_band_label"),
            str_col.replace_strict(mapping, default=len(ordered)).cast(pl.Int32).alias("_band_idx"),
        )
        return out, ordered, []

    # Numeric (integer or float)
    spec = spec_override or col_schema.display_banding or DisplayBandingSpec()
    is_int = col_schema.semantic_type == "integer"

    # Exact display mode for low-cardinality discrete integers
    n_unique = int(df[col].drop_nulls().n_unique())
    if spec.strategy == "exact" or (is_int and n_unique <= 15 and spec_override is None and spec.strategy != "custom"):
        unique_vals = sorted(df[col].drop_nulls().cast(pl.Float64).unique().to_list())
        labels = [_format_num(float(v), is_int) for v in unique_vals]
        val_to_idx = {float(v): idx for idx, v in enumerate(unique_vals)}
        val_to_lbl = {float(v): lbl for v, lbl in zip(unique_vals, labels, strict=True)}

        has_null = df[col].null_count() > 0
        if has_null:
            labels.append("(Missing)")

        miss_idx = len(unique_vals)
        x_f = pl.col(col).cast(pl.Float64)
        out = df.with_columns(
            x_f.replace_strict(val_to_idx, default=miss_idx).cast(pl.Int32).alias("_band_idx"),
            x_f.replace_strict(val_to_lbl, default="(Missing)").cast(pl.String).alias("_band_label"),
        )
        return out, labels, []

    # Continuous banding via interior cuts
    cuts = compute_numeric_cuts(df, col, spec, weight_col=weight_col)
    valid_min = df[col].drop_nulls().cast(pl.Float64).min()
    valid_max = df[col].drop_nulls().cast(pl.Float64).max()

    if valid_min is None or valid_max is None:
        out = df.with_columns(
            pl.lit(0, dtype=pl.Int32).alias("_band_idx"),
            pl.lit("(Missing)").alias("_band_label"),
        )
        return out, ["(Missing)"], []

    min_f = float(valid_min)
    max_f = float(valid_max)

    if not cuts:
        lbl = (
            _format_num(min_f, is_int)
            if min_f == max_f
            else f"[{_format_num(min_f, is_int)}, {_format_num(max_f, is_int)}]"
        )
        has_null = df[col].null_count() > 0
        labels = [lbl] + (["(Missing)"] if has_null else [])
        out = df.with_columns(
            pl.when(pl.col(col).is_null())
            .then(pl.lit(1, dtype=pl.Int32))
            .otherwise(pl.lit(0, dtype=pl.Int32))
            .alias("_band_idx"),
            pl.when(pl.col(col).is_null())
            .then(pl.lit("(Missing)"))
            .otherwise(pl.lit(lbl))
            .alias("_band_label"),
        )
        return out, labels, []

    boundaries = [min_f, *cuts, max_f]
    labels: list[str] = []
    for i in range(len(boundaries) - 1):
        lo = _format_num(boundaries[i], is_int)
        hi = _format_num(boundaries[i + 1], is_int)
        closing = "]" if i == len(boundaries) - 2 else ")"
        labels.append(f"[{lo}, {hi}{closing}")

    has_null = df[col].null_count() > 0
    if has_null:
        labels.append("(Missing)")

    # Build vectorized Polars band index expression using cuts
    x_col = pl.col(col).cast(pl.Float64)
    idx_expr = pl.when(x_col.is_null()).then(pl.lit(len(cuts) + 1, dtype=pl.Int32))
    for i, cut in enumerate(cuts):
        idx_expr = idx_expr.when(x_col < cut).then(pl.lit(i, dtype=pl.Int32))
    idx_expr = idx_expr.otherwise(pl.lit(len(cuts), dtype=pl.Int32))

    idx_to_label = {i: lbl for i, lbl in enumerate(labels)}
    out = df.with_columns(idx_expr.alias("_band_idx")).with_columns(
        pl.col("_band_idx").replace_strict(idx_to_label, default="(Missing)").alias("_band_label")
    )
    return out, labels, cuts
