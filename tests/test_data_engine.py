"""Tests for Polars data ingestion, profiling, and display-only banding."""

from __future__ import annotations

import io

import polars as pl
import pytest

from badge.data.banding import assign_display_bands
from badge.data.profiler import infer_schema, ingest_bytes, profile_dataset
from badge.data.sample import generate_motor_sample
from badge.data.schema import DisplayBandingSpec


def test_sample_dataset_and_schema_inference() -> None:
    df = generate_motor_sample(n_rows=1_000, seed=7)
    assert df.height == 1_000
    assert {"driver_age", "vehicle_value", "bonus_malus", "exposure", "claim_count", "claim_amount"} <= set(
        df.columns
    )

    schema = infer_schema(df, dataset_id="ds1", name="Sample")
    cols = schema.columns_by_name()
    assert cols["policy_id"].role == "ignored"
    assert cols["exposure"].role == "exposure"
    assert cols["claim_count"].role == "target"
    assert cols["bonus_malus"].semantic_type == "ordinal"
    assert cols["bonus_malus"].ordinal_order == [f"BM_{i}" for i in range(1, 8)]
    assert cols["driver_age"].semantic_type == "integer"
    assert cols["vehicle_value"].semantic_type == "float"


def test_ingest_csv_and_parquet() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    csv_bytes = df.write_csv().encode("utf-8")
    loaded_csv = ingest_bytes(csv_bytes, "test.csv")
    assert loaded_csv.height == 3

    buf = io.BytesIO()
    df.write_parquet(buf)
    loaded_pq = ingest_bytes(buf.getvalue(), "test.parquet")
    assert loaded_pq.equals(df)

    with pytest.raises(ValueError, match="Unsupported file format"):
        ingest_bytes(b"hello", "data.xlsx")


def test_display_banding_preserves_original_values() -> None:
    df = generate_motor_sample(n_rows=1_500, seed=12)
    schema = infer_schema(df, dataset_id="ds1", name="Sample")
    col_schema = schema.get_column("vehicle_value")

    raw_before = df["vehicle_value"].to_list()
    banded, labels, cuts = assign_display_bands(
        df=df,
        col_schema=col_schema,
        spec_override=DisplayBandingSpec(strategy="exposure_quantile", n_bins=8),
        weight_col="exposure",
    )
    assert banded["vehicle_value"].to_list() == raw_before
    assert len(labels) == len(cuts) + 1
    assert 2 <= len(labels) <= 8

    # Custom cuts
    banded_custom, labels_custom, cuts_custom = assign_display_bands(
        df=df,
        col_schema=col_schema,
        spec_override=DisplayBandingSpec(strategy="custom", n_bins=4, custom_cuts=[40_000, 80_000, 120_000]),
        weight_col="exposure",
    )
    assert cuts_custom == [40_000.0, 80_000.0, 120_000.0]
    assert len(labels_custom) == 4
    assert banded_custom["_band_idx"].null_count() == 0


def test_profile_dataset_lazy() -> None:
    df = generate_motor_sample(n_rows=500, seed=3)
    profiles = profile_dataset(df.lazy())
    assert len(profiles) == df.width
    age_prof = next(p for p in profiles if p.name == "driver_age")
    assert age_prof.n_rows == 500
    assert age_prof.n_null == 0
    assert age_prof.min_value is not None and age_prof.min_value >= 18


def test_can_be_linear_flags_numeric_and_convertible_columns() -> None:
    df = pl.DataFrame(
        {
            "age": [18, 25, 40],
            "score_txt": ["1.5", "2.0", "3.5"],  # convertible text
            "region": ["N", "S", "E"],  # non-numeric
            "bm_num": [1, 2, 3],  # ordinal-like integer
        }
    )
    schema = infer_schema(df, dataset_id="lin", name="Linear Check")
    cols = schema.columns_by_name()
    assert cols["age"].can_be_linear is True
    assert cols["score_txt"].can_be_linear is True
    assert cols["region"].can_be_linear is False
    assert cols["bm_num"].can_be_linear is True

    profiles = {p.name: p for p in profile_dataset(df.lazy())}
    assert profiles["score_txt"].can_be_linear is True
    assert profiles["region"].can_be_linear is False
