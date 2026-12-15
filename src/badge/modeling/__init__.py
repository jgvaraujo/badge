"""Actuarial GLM modeling engine powered by Polars and glum."""

from badge.modeling.spec import (
    ColumnModelingSettings,
    FamilyType,
    InteractionSpec,
    LinkType,
    MissingPolicy,
    ModelSpec,
    TermSpec,
    TermType,
)
from badge.modeling.trainer import fit_glm_model
from badge.modeling.transforms import TransformSpec
from badge.modeling.validator import ValidationIssue, validate_model_spec

__all__ = [
    "ColumnModelingSettings",
    "FamilyType",
    "InteractionSpec",
    "LinkType",
    "MissingPolicy",
    "ModelSpec",
    "TermSpec",
    "TermType",
    "TransformSpec",
    "ValidationIssue",
    "fit_glm_model",
    "validate_model_spec",
]
