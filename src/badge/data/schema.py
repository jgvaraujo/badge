"""Pydantic schemas for dataset metadata and display-only banding."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

SemanticType = Literal["categorical", "ordinal", "integer", "float"]
ColumnRole = Literal["feature", "target", "exposure", "weight", "ignored"]
BandingStrategy = Literal["exposure_quantile", "quantile", "equal_width", "custom", "exact"]


class DisplayBandingSpec(BaseModel):
    """Display-only banding configuration for numeric/continuous variables.

    Raw values are never overwritten; these bands are computed lazily in Polars
    only for chart aggregation and inspection.
    """

    strategy: BandingStrategy = "exposure_quantile"
    n_bins: int = Field(default=10, ge=2, le=50)
    custom_cuts: list[float] | None = None

    @field_validator("custom_cuts")
    @classmethod
    def _validate_custom_cuts(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        cleaned = sorted({float(v) for v in value})
        if len(cleaned) < 1:
            return None
        return cleaned


class ColumnSchema(BaseModel):
    """Semantic metadata for a single column in a dataset."""

    name: str
    raw_dtype: str
    semantic_type: SemanticType
    role: ColumnRole = "feature"
    ordinal_order: list[str] | None = None
    display_banding: DisplayBandingSpec | None = None
    description: str = ""
    can_be_linear: bool = False


class ColumnProfile(BaseModel):
    """Summary statistics computed lazily in Polars for Data Studio inspection."""

    name: str
    raw_dtype: str
    n_rows: int
    n_null: int
    null_pct: float
    n_unique: int
    min_value: float | str | None = None
    median_value: float | None = None
    mean_value: float | None = None
    max_value: float | str | None = None
    std_value: float | None = None
    top_values: list[dict[str, str | int | float]] = Field(default_factory=list)
    can_be_linear: bool = False


class DatasetSchema(BaseModel):
    """Full schema associated with an immutable raw Parquet dataset."""

    dataset_id: str
    name: str
    n_rows: int
    n_cols: int
    columns: list[ColumnSchema]

    def get_column(self, name: str) -> ColumnSchema:
        for col in self.columns:
            if col.name == name:
                return col
        raise KeyError(f"Column '{name}' not found in dataset schema '{self.dataset_id}'.")

    def columns_by_name(self) -> dict[str, ColumnSchema]:
        return {col.name: col for col in self.columns}
