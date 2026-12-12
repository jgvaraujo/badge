"""Safe variable transforms for GLM terms (log, sqrt, polynomials, manual expressions)."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

TransformKind = Literal["none", "log", "log1p", "sqrt", "poly", "manual"]

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_clip(arr: np.ndarray, a_min: float | None = None, a_max: float | None = None) -> np.ndarray:
    return np.clip(arr, a_min, a_max)


_SAFE_FUNCS: dict[str, Any] = {
    "log": np.log,
    "log1p": np.log1p,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "min": np.minimum,
    "max": np.maximum,
    "clip": _safe_clip,
    "pow": np.power,
}


class TransformSpec(BaseModel):
    """Per-term transform applied during GLM design-matrix construction."""

    kind: TransformKind = "none"
    degree: int = Field(default=2, ge=2, le=3)
    expression: str | None = None

    @field_validator("expression")
    @classmethod
    def _strip_expression(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _validate_kind_fields(self) -> TransformSpec:
        if self.kind == "manual" and not self.expression:
            raise ValueError("Manual transforms require a non-empty expression in x.")
        if self.kind == "poly" and self.degree not in {2, 3}:
            raise ValueError("Polynomial degree must be 2 or 3.")
        return self

    def is_active(self) -> bool:
        return self.kind != "none"

    def display_label(self) -> str:
        if self.kind == "none":
            return "none"
        if self.kind == "poly":
            return f"poly{self.degree}"
        if self.kind == "manual":
            return f"manual({self.expression})"
        return self.kind


def _eval_node(node: ast.AST, x: np.ndarray) -> np.ndarray | float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, x)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ValueError("Only numeric constants are allowed in transform expressions.")
    if isinstance(node, ast.Name):
        if node.id == "x":
            return x
        raise ValueError(f"Unknown name '{node.id}'. Only 'x' is allowed.")
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError("Unsupported unary operator in transform expression.")
        return op(_eval_node(node.operand, x))  # type: ignore[operator]
    if isinstance(node, ast.BinOp):
        op = _BINARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError("Unsupported binary operator in transform expression.")
        return op(_eval_node(node.left, x), _eval_node(node.right, x))  # type: ignore[operator]
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls are allowed.")  # noqa: TRY004
        fn_name = node.func.id
        if fn_name not in _SAFE_FUNCS:
            raise ValueError(
                f"Function '{fn_name}' is not allowed. "
                f"Allowed: {', '.join(sorted(_SAFE_FUNCS))}."
            )
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed in transform expressions.")
        args = [_eval_node(arg, x) for arg in node.args]
        return _SAFE_FUNCS[fn_name](*args)
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def validate_manual_expression(expression: str) -> None:
    """Parse and validate a manual expression without evaluating it."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid transform expression syntax: {exc.msg}") from exc
    # Dry-run with a tiny array to exercise the whitelist
    _eval_node(tree, np.array([1.0, 2.0], dtype=np.float64))


def evaluate_manual_expression(expression: str, x: np.ndarray) -> np.ndarray:
    """Safely evaluate a whitelist-restricted expression in x."""
    tree = ast.parse(expression, mode="eval")
    result = _eval_node(tree, np.asarray(x, dtype=np.float64))
    arr = np.asarray(result, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(x.shape, float(arr), dtype=np.float64)
    if arr.shape != x.shape:
        raise ValueError("Transform expression must return a value per observation.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Transform expression produced non-finite values.")
    return arr


def check_transform_domain(kind: TransformKind, x: np.ndarray, expression: str | None = None) -> str | None:
    """Return an error message if the raw values violate the transform domain, else None."""
    x = np.asarray(x, dtype=np.float64)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return "Column has no finite values for the requested transform."
    if kind == "log" and float(np.min(finite)) <= 0:
        return "log(x) requires all values to be strictly positive."
    if kind == "log1p" and float(np.min(finite)) <= -1:
        return "log1p(x) requires all values to be greater than -1."
    if kind == "sqrt" and float(np.min(finite)) < 0:
        return "sqrt(x) requires all values to be non-negative."
    if kind == "manual":
        if not expression:
            return "Manual transform requires an expression."
        try:
            validate_manual_expression(expression)
            evaluate_manual_expression(expression, finite[: min(200, finite.size)])
        except ValueError as exc:
            return str(exc)
    return None


def apply_transform_bases(
    x: np.ndarray,
    transform: TransformSpec | None,
) -> list[tuple[str, np.ndarray]]:
    """Return named transformed bases for a linear term.

    Returns one or more (suffix, array) pairs:
    - none / log / log1p / sqrt / manual -> single base with empty or descriptive suffix
    - poly degree d -> bases poly_1 .. poly_d on the original scale of x
    """
    x = np.asarray(x, dtype=np.float64)
    if transform is None or transform.kind == "none":
        return [("", x)]

    kind = transform.kind
    if kind == "log":
        return [("log", np.log(x))]
    if kind == "log1p":
        return [("log1p", np.log1p(x))]
    if kind == "sqrt":
        return [("sqrt", np.sqrt(x))]
    if kind == "poly":
        return [(f"poly_{p}", np.power(x, p)) for p in range(1, transform.degree + 1)]
    if kind == "manual":
        assert transform.expression is not None
        return [("manual", evaluate_manual_expression(transform.expression, x))]
    return [("", x)]


def evaluate_transform_effect(
    x_mean: float,
    transform: TransformSpec | None,
    betas: list[float],
    shifts: list[float],
    scales: list[float],
    ref_value: float,
) -> float:
    """Linear-predictor contribution of a (possibly transformed) term at original-scale x_mean.

    Betas are on the original transformed-base scale (already un-standardized).
    For standardized fits, shifts/scales describe the internal standardization of each base.
    The contribution is relative to the portfolio reference value.
    """
    x = np.asarray([x_mean], dtype=np.float64)
    ref = np.asarray([ref_value], dtype=np.float64)
    bases_x = apply_transform_bases(x, transform)
    bases_ref = apply_transform_bases(ref, transform)
    if len(bases_x) != len(betas):
        raise ValueError("Mismatch between transform bases and coefficient vector.")

    eta = 0.0
    for (_suffix, bx), (_s2, br), beta, shift, scale in zip(
        bases_x, bases_ref, betas, shifts, scales, strict=True
    ):
        # beta is already on original base scale; contribution is beta * (base(x) - base(ref))
        eta += float(beta) * (float(bx[0]) - float(br[0]))
    return eta


def evaluate_transform_effect_se(
    x_mean: float,
    transform: TransformSpec | None,
    betas: list[float],
    cov: np.ndarray | None,
    shifts: list[float],
    scales: list[float],
    ref_value: float,
    se_fallback: list[float | None] | None = None,
) -> float | None:
    """SE of the linear-predictor contribution using the coefficient covariance submatrix.

    For a single base this reduces to |base(x)-base(ref)| * se.
    For polynomials: SE = sqrt(v^T Cov v) where v_j = base_j(x) - base_j(ref).
    """
    x = np.asarray([x_mean], dtype=np.float64)
    ref = np.asarray([ref_value], dtype=np.float64)
    bases_x = apply_transform_bases(x, transform)
    bases_ref = apply_transform_bases(ref, transform)
    v = np.array(
        [float(bx[0]) - float(br[0]) for (_s, bx), (_t, br) in zip(bases_x, bases_ref, strict=True)],
        dtype=np.float64,
    )
    if cov is not None and cov.shape == (len(v), len(v)):
        # Cov stored on standardized scale if standardized; convert to original-scale betas
        # Our stored betas are already original-scale (beta_fit / scale).
        # Cov from glum is on the fitted (possibly standardized) scale.
        # We store cov_original where cov_orig[i,j] = cov_fit[i,j] / (scale_i * scale_j)
        var = float(v @ cov @ v)
        if var < 0 and abs(var) < 1e-14:
            var = 0.0
        if var >= 0 and math.isfinite(var):
            return math.sqrt(var)

    # Fallback: independent SE approximation when covariance is unavailable
    if se_fallback is not None and len(se_fallback) == len(v):
        var = 0.0
        for vi, se in zip(v, se_fallback, strict=True):
            if se is None or not math.isfinite(se):
                return None
            var += (vi * float(se)) ** 2
        return math.sqrt(var) if var >= 0 else None
    return None
