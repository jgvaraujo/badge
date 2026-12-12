"""Declarative GLM model specification designed for persistence and future comparison."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from badge.modeling.transforms import TransformSpec

FamilyType = Literal["poisson", "gamma", "tweedie", "binomial", "gaussian"]
LinkType = Literal["auto", "log", "identity", "logit"]
TermType = Literal["categorical", "ordinal", "linear"]


class TermSpec(BaseModel):
    """Single predictor term in a GLM formula."""

    column: str
    term_type: TermType
    base_level: str | None = None
    transform: TransformSpec | None = None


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
