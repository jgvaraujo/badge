"""Actuarial GLM modeling engine powered by Polars and glum."""

from badge.modeling.spec import FamilyType, InteractionSpec, LinkType, ModelSpec, TermSpec, TermType
from badge.modeling.trainer import fit_glm_model
from badge.modeling.transforms import TransformSpec
from badge.modeling.validator import ValidationIssue, validate_model_spec

__all__ = [
    "FamilyType",
    "InteractionSpec",
    "LinkType",
    "ModelSpec",
    "TermSpec",
    "TermType",
    "TransformSpec",
    "ValidationIssue",
    "fit_glm_model",
    "validate_model_spec",
]
