"""REST endpoints for GLM Studio (model validation, fitting, listing, and management)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from badge.modeling.spec import ModelSpec
from badge.modeling.trainer import fit_glm_model
from badge.modeling.validator import ValidationIssue, validate_model_spec
from badge.storage.workspace import ModelRecord, WorkspaceStore

router = APIRouter(prefix="/api/models", tags=["models"])


def _store(request: Request) -> WorkspaceStore:
    return request.app.state.store


class RenameModelRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str | None = None


@router.get("", response_model=list[ModelRecord])
def list_models(request: Request, dataset_id: str | None = None) -> list[ModelRecord]:
    return _store(request).list_models(dataset_id=dataset_id)


@router.post("/validate", response_model=list[ValidationIssue])
def validate_model(request: Request, spec: ModelSpec) -> list[ValidationIssue]:
    store = _store(request)
    try:
        schema = store.get_schema(spec.dataset_id)
        needed = list(
            dict.fromkeys(
                c
                for c in [spec.target, spec.exposure, spec.weight, *(t.column for t in spec.terms)]
                if c and c in schema.columns_by_name()
            )
        )
        df = store.read_dataset(spec.dataset_id, columns=needed if needed else None)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return validate_model_spec(df, schema, spec)


@router.post("/fit")
def fit_model(request: Request, spec: ModelSpec) -> dict[str, Any]:
    store = _store(request)
    try:
        schema = store.get_schema(spec.dataset_id)
        needed = list(
            dict.fromkeys(
                c
                for c in [spec.target, spec.exposure, spec.weight, *(t.column for t in spec.terms)]
                if c and c in schema.columns_by_name()
            )
        )
        df = store.read_dataset(spec.dataset_id, columns=needed if needed else None)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        metrics, artifact, predictions, issues, fit_time_ms = fit_glm_model(df, schema, spec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model fit failed: {exc}") from exc

    record = store.save_model(
        dataset_id=spec.dataset_id,
        name=spec.name,
        description=spec.description,
        family=spec.family,
        link=artifact["resolved_link"],
        target=spec.target,
        exposure=spec.exposure,
        weight=spec.weight,
        spec=spec.model_dump(),
        metrics=metrics,
        warnings=[w.model_dump() for w in issues if w.severity == "warning"],
        fit_time_ms=fit_time_ms,
        artifact=artifact,
        predictions=predictions,
        parent_model_id=spec.parent_model_id,
    )

    return {
        "model": record.model_dump(),
        "parameter_table": artifact["parameter_table"],
        "base_levels": artifact["base_levels"],
        "numeric_scalers": artifact["numeric_scalers"],
    }


@router.get("/{model_id}")
def get_model_detail(request: Request, model_id: str) -> dict[str, Any]:
    store = _store(request)
    try:
        record = store.get_model(model_id)
        artifact = store.load_model_artifact(model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {
        "model": record.model_dump(),
        "parameter_table": artifact.get("parameter_table", []),
        "base_levels": artifact.get("base_levels", {}),
        "numeric_scalers": artifact.get("numeric_scalers", {}),
    }


@router.patch("/{model_id}", response_model=ModelRecord)
def rename_model(
    request: Request,
    model_id: str,
    payload: RenameModelRequest,
) -> ModelRecord:
    store = _store(request)
    try:
        store.get_model(model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return store.rename_model(model_id, name=payload.name, description=payload.description)


@router.delete("/{model_id}")
def delete_model(request: Request, model_id: str) -> dict[str, str]:
    store = _store(request)
    try:
        store.get_model(model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    store.delete_model(model_id)
    return {"status": "deleted", "id": model_id}
