"""Polars-powered ingestion, schema inference, and lazy dataset profiling."""

from __future__ import annotations

import io
import math
import re
from pathlib import Path

import polars as pl

from badge.data.schema import (
    ColumnProfile,
    ColumnRole,
    ColumnSchema,
    DatasetSchema,
    DisplayBandingSpec,
    SemanticType,
)

_INTEGER_DTYPES = (
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
)
_FLOAT_DTYPES = (pl.Float32, pl.Float64, pl.Decimal)


def ingest_bytes(content: bytes, filename: str) -> pl.DataFrame:
    """Read uploaded CSV, TSV, or Parquet bytes into a Polars DataFrame."""
    suffix = Path(filename).suffix.lower()
    buffer = io.BytesIO(content)
    if suffix in {".parquet", ".pq"}:
        df = pl.read_parquet(buffer)
    elif suffix == ".tsv":
        df = pl.read_csv(buffer, separator="\t", infer_schema_length=10_000)
    elif suffix == ".csv":
        df = pl.read_csv(buffer, infer_schema_length=10_000)
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Upload .parquet, .csv, or .tsv.")

    if df.height == 0 or df.width == 0:
        raise ValueError("Uploaded dataset is empty.")
    return df


def _natural_sort_key(value: str) -> list[int | str]:
    parts = re.split(r"(\d+)", value)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def column_can_be_linear(series: pl.Series) -> bool:
    """True when every non-null value casts cleanly to Float64 (no new nulls introduced)."""
    dtype = series.dtype
    if dtype in _INTEGER_DTYPES or dtype in _FLOAT_DTYPES:
        return True
    if dtype == pl.Boolean:
        return True
    non_null = series.drop_nulls()
    if non_null.len() == 0:
        return False
    casted = non_null.cast(pl.Float64, strict=False)
    return int(casted.null_count()) == 0


def _guess_role(col_name: str, semantic_type: SemanticType, n_unique: int, n_rows: int) -> ColumnRole:
    lower = col_name.lower().strip()
    if lower in {"id", "policy_id", "row_id", "record_id"} or (
        lower.endswith("_id") and n_unique >= 0.95 * max(n_rows, 1)
    ):
        return "ignored"
    if lower in {"exposure", "earned_exposure", "policy_years", "exposicao"}:
        return "exposure"
    if lower in {"weight", "sample_weight", "peso"}:
        return "weight"
    if lower in {
        "claim_count",
        "claimnb",
        "claims",
        "sinistros",
        "target",
        "y",
    }:
        return "target"
    return "feature"


def infer_schema(df: pl.DataFrame, dataset_id: str, name: str) -> DatasetSchema:
    """Infer semantic types, roles, and display banding defaults."""
    columns: list[ColumnSchema] = []
    n_rows = df.height

    for col_name, dtype in zip(df.columns, df.dtypes, strict=True):
        series = df[col_name]
        n_unique = int(series.n_unique())
        ordinal_order: list[str] | None = None
        display_banding: DisplayBandingSpec | None = None

        if dtype in _INTEGER_DTYPES:
            semantic_type: SemanticType = "integer"
            if n_unique <= 15:
                display_banding = DisplayBandingSpec(strategy="exact", n_bins=max(2, min(n_unique, 15)))
            else:
                display_banding = DisplayBandingSpec(strategy="exposure_quantile", n_bins=10)
        elif dtype in _FLOAT_DTYPES:
            semantic_type = "float"
            display_banding = DisplayBandingSpec(strategy="exposure_quantile", n_bins=10)
        elif dtype == pl.Boolean:
            semantic_type = "categorical"
        else:
            # String / Categorical / Enum
            non_null_vals = [str(v) for v in series.drop_nulls().unique().to_list()]
            sorted_vals = sorted(non_null_vals, key=_natural_sort_key)
            # Detect numbered ordinal patterns like BM_1..BM_7 or Tier_1..Tier_5
            if (
                2 <= len(sorted_vals) <= 30
                and all(re.search(r"\d+$", v) for v in sorted_vals)
                and len({re.sub(r"\d+$", "", v) for v in sorted_vals}) == 1
            ):
                semantic_type = "ordinal"
                ordinal_order = sorted_vals
            else:
                semantic_type = "categorical"

        role = _guess_role(col_name, semantic_type, n_unique, n_rows)
        can_linear = column_can_be_linear(series)
        if can_linear and semantic_type in {"ordinal", "categorical"} and display_banding is None:
            display_banding = DisplayBandingSpec(strategy="exposure_quantile", n_bins=10)
        columns.append(
            ColumnSchema(
                name=col_name,
                raw_dtype=str(dtype),
                semantic_type=semantic_type,
                role=role,
                ordinal_order=ordinal_order,
                display_banding=display_banding,
                can_be_linear=can_linear,
            )
        )

    return DatasetSchema(
        dataset_id=dataset_id,
        name=name,
        n_rows=df.height,
        n_cols=df.width,
        columns=columns,
    )


def _safe_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
        if math.isnan(f):
            return None
        return round(f, 6)
    except (TypeError, ValueError):
        return None


def profile_dataset(lf: pl.LazyFrame) -> list[ColumnProfile]:
    """Compute column summary profiles lazily in Polars without loading raw rows into JSON."""
    schema = lf.collect_schema()
    n_rows = int(lf.select(pl.len()).collect().item())
    profiles: list[ColumnProfile] = []

    # Collect scalar stats in a single vectorized pass where possible
    exprs: list[pl.Expr] = []
    for col_name, dtype in schema.items():
        exprs.append(pl.col(col_name).null_count().alias(f"{col_name}__n_null"))
        exprs.append(pl.col(col_name).n_unique().alias(f"{col_name}__n_unique"))
        if dtype in _INTEGER_DTYPES or dtype in _FLOAT_DTYPES:
            exprs.append(pl.col(col_name).min().alias(f"{col_name}__min"))
            exprs.append(pl.col(col_name).median().alias(f"{col_name}__median"))
            exprs.append(pl.col(col_name).mean().alias(f"{col_name}__mean"))
            exprs.append(pl.col(col_name).max().alias(f"{col_name}__max"))
            exprs.append(pl.col(col_name).std().alias(f"{col_name}__std"))

    stats_df = lf.select(exprs).collect()
    stats = stats_df.row(0, named=True) if stats_df.height > 0 else {}

    for col_name, dtype in schema.items():
        n_null = int(stats.get(f"{col_name}__n_null", 0) or 0)
        n_unique = int(stats.get(f"{col_name}__n_unique", 0) or 0)
        is_numeric = dtype in _INTEGER_DTYPES or dtype in _FLOAT_DTYPES

        top_df = (
            lf.select(pl.col(col_name).cast(pl.String).fill_null("(Missing)").alias("value"))
            .group_by("value")
            .agg(pl.len().alias("count"))
            .sort("count", descending=True)
            .head(8)
            .collect()
        )
        top_values = [
            {
                "value": str(row["value"]),
                "count": int(row["count"]),
                "pct": round(100.0 * int(row["count"]) / max(n_rows, 1), 2),
            }
            for row in top_df.iter_rows(named=True)
        ]

        sample = lf.select(pl.col(col_name)).collect()[col_name]
        can_linear = column_can_be_linear(sample)

        profiles.append(
            ColumnProfile(
                name=col_name,
                raw_dtype=str(dtype),
                n_rows=n_rows,
                n_null=n_null,
                null_pct=round(100.0 * n_null / max(n_rows, 1), 3),
                n_unique=n_unique,
                min_value=_safe_float(stats.get(f"{col_name}__min")) if is_numeric else None,
                median_value=_safe_float(stats.get(f"{col_name}__median")) if is_numeric else None,
                mean_value=_safe_float(stats.get(f"{col_name}__mean")) if is_numeric else None,
                max_value=_safe_float(stats.get(f"{col_name}__max")) if is_numeric else None,
                std_value=_safe_float(stats.get(f"{col_name}__std")) if is_numeric else None,
                top_values=top_values,
                can_be_linear=can_linear,
            )
        )

    return profiles
