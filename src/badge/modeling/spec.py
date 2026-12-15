"""Declarative GLM model specification designed for persistence and future comparison."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from badge.modeling.transforms import TransformSpec

FamilyType = Literal["poisson", "gamma", "tweedie", "binomial", "gaussian"]
LinkType = Literal["auto", "log", "identity", "logit"]
TermType = Literal["categorical", "ordinal", "linear"]
MissingStrategy = Literal["level", "impute_constant", "impute_median", "impute_mean", "error"]


class MissingPolicy(BaseModel):
    """How nulls in a predictor column are handled before design-matrix construction."""

    strategy: MissingStrategy = "level"
    missing_level: str = "(Missing)"
    fill_value: float | str | None = None

    @classmethod
    def default_for_term_type(cls, term_type: TermType) -> MissingPolicy:
        if term_type in {"categorical", "ordinal"}:
            return cls(strategy="level", missing_level="(Missing)")
        return cls(strategy="impute_median")


class ColumnModelingSettings(BaseModel):
    """Per-column modeling settings (gear icon on the variable root)."""

    column: str
    missing: MissingPolicy = Field(default_factory=MissingPolicy)


class TermSpec(BaseModel):
    """Single predictor term / variant in a GLM formula."""

    column: str
    term_type: TermType
    base_level: str | None = None
    variant_id: str = "basic"
    label: str = "Básico"
    transform: TransformSpec = Field(default_factory=TransformSpec)

    def design_key(self) -> str:
        """Stable key distinguishing this variant among terms on the same source column."""
        if self.variant_id == "basic" and self.transform.is_identity():
            return self.column
        safe_vid = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in self.variant_id)
        return f"{self.column}__{safe_vid}"

    def formula_column(self, base_suffix: str = "") -> str:
        """Column name placed into the design frame / formulaic formula."""
        key = self.design_key()
        if not base_suffix:
            return key
        return f"{key}__{base_suffix}"


class InteractionSpec(BaseModel):
    """Two-way interaction specification (prepared for Phase 2 UI and supported in engine)."""

    left: str
    right: str


class ModelSpec(BaseModel):
    """Full declarative specification for a GLM run."""

    dataset_id: str
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    family: FamilyType = "poisson"
    link: LinkType = "auto"
    tweedie_power: float = Field(default=1.5, gt=1.0, lt=2.0)
    target: str
    exposure: str | None = None
    weight: str | None = None
    terms: list[TermSpec] = Field(default_factory=list)
    interactions: list[InteractionSpec] = Field(default_factory=list)
    column_settings: list[ColumnModelingSettings] = Field(default_factory=list)
    standardize_numeric: bool = True
    alpha: float = Field(default=0.0, ge=0.0)
    l1_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    robust_se: bool = False
    parent_model_id: str | None = None

    def resolved_link(self) -> str:
        if self.link != "auto":
            return self.link
        return {
            "poisson": "log",
            "gamma": "log",
            "tweedie": "log",
            "binomial": "logit",
            "gaussian": "identity",
        }[self.family]

    def settings_for(self, column: str, term_type: TermType | None = None) -> ColumnModelingSettings:
        for item in self.column_settings:
            if item.column == column:
                return item
        missing = (
            MissingPolicy.default_for_term_type(term_type)
            if term_type is not None
            else MissingPolicy()
        )
        return ColumnModelingSettings(column=column, missing=missing)
