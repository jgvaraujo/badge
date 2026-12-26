"""REST endpoints for GLM Studio (model validation, fitting, listing, and management)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from badge.modeling.spec import ModelSpec
from badge.modeling.trainer import fit_glm_model
from badge.modeling.validator import ValidationIssue, validate_model_spec
from badge.storage.workspace import ModelRecord, WorkspaceStore

router = APIRouter(prefix="/api/models", tags=["models"])


def _store(request: Request) -> WorkspaceStore:
    return request.app.state.store


def _model_detail(store: WorkspaceStore, model_id: str) -> dict[str, Any]:
    record = store.get_model(model_id)
    artifact = store.load_model_artifact(model_id)
    return {
        "model": record.model_dump(),
        "parameter_table": artifact.get("parameter_table", []),
        "base_levels": artifact.get("base_levels", {}),
        "numeric_scalers": artifact.get("numeric_scalers", {}),
        "is_draft": store.is_draft_id(model_id),
    }


class RenameModelRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str | None = None


class SaveModelRequest(BaseModel):
    dataset_id: str
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    mode: Literal["new", "overwrite"] = "new"
    overwrite_model_id: str | None = None
    parent_model_id: str | None = None


class DraftBuilderPayload(BaseModel):
    state: dict[str, Any]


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
    """Fit GLM into the per-dataset draft slot (does not appear in saved models list)."""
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

    draft_id = store.draft_model_id(spec.dataset_id)
    record = store.save_model(
        dataset_id=spec.dataset_id,
        name="Rascunho",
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
        model_id=draft_id,
        replace_existing=True,
    )

    return {
        "model": record.model_dump(),
        "parameter_table": artifact["parameter_table"],
        "base_levels": artifact["base_levels"],
        "numeric_scalers": artifact["numeric_scalers"],
        "is_draft": True,
    }


@router.post("/save")
def save_model_from_draft(request: Request, payload: SaveModelRequest) -> dict[str, Any]:
    """Promote the fitted draft to a permanent model (new or overwrite)."""
    store = _store(request)
    if payload.mode == "overwrite":
        if not payload.overwrite_model_id:
            raise HTTPException(
                status_code=400, detail="overwrite_model_id is required when mode=overwrite."
            )
        if store.is_draft_id(payload.overwrite_model_id):
            raise HTTPException(status_code=400, detail="Cannot overwrite a draft id.")
        try:
            existing = store.get_model(payload.overwrite_model_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if existing.dataset_id != payload.dataset_id:
            raise HTTPException(
                status_code=400, detail="overwrite_model_id belongs to another dataset."
            )

    try:
        store.get_model(store.draft_model_id(payload.dataset_id))
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=400,
            detail="Nenhum rascunho treinado para salvar. Treine o modelo antes.",
        ) from exc

    try:
        record = store.promote_draft(
            dataset_id=payload.dataset_id,
            name=store.resolve_saved_model_name(payload.dataset_id, payload.name),
            description=payload.description,
            overwrite_model_id=payload.overwrite_model_id if payload.mode == "overwrite" else None,
            parent_model_id=payload.parent_model_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Save failed: {exc}") from exc

    return _model_detail(store, record.id)


@router.get("/draft/{dataset_id}")
def get_draft(request: Request, dataset_id: str) -> dict[str, Any]:
    store = _store(request)
    draft_id = store.draft_model_id(dataset_id)
    try:
        return _model_detail(store, draft_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="No fitted draft for this dataset.") from exc


@router.get("/draft/{dataset_id}/builder")
def get_draft_builder(request: Request, dataset_id: str) -> dict[str, Any]:
    store = _store(request)
    state = store.load_draft_builder(dataset_id)
    return {"dataset_id": dataset_id, "state": state}


@router.put("/draft/{dataset_id}/builder")
def put_draft_builder(
    request: Request, dataset_id: str, payload: DraftBuilderPayload
) -> dict[str, str]:
    store = _store(request)
    store.save_draft_builder(dataset_id, payload.state)
    return {"status": "saved", "dataset_id": dataset_id}


@router.delete("/draft/{dataset_id}")
def delete_draft(request: Request, dataset_id: str) -> dict[str, str]:
    """Remove fitted draft and builder state for a dataset (observe-only mode)."""
    store = _store(request)
    draft_id = store.draft_model_id(dataset_id)
    try:
        store.get_model(draft_id)
        store.delete_model(draft_id)
    except FileNotFoundError:
        pass
    store.clear_draft_builder(dataset_id)
    return {"status": "deleted", "dataset_id": dataset_id, "id": draft_id}


@router.get("/{model_id}")
def get_model_detail(request: Request, model_id: str) -> dict[str, Any]:
    store = _store(request)
    try:
        return _model_detail(store, model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/{model_id}", response_model=ModelRecord)
def rename_model(
    request: Request,
    model_id: str,
    payload: RenameModelRequest,
) -> ModelRecord:
    store = _store(request)
    if store.is_draft_id(model_id):
        raise HTTPException(status_code=400, detail="Cannot rename a draft model.")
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
    if store.is_draft_id(model_id):
        dataset_id = model_id.removeprefix("draft__")
        store.clear_draft_builder(dataset_id)
    store.delete_model(model_id)
    return {"status": "deleted", "id": model_id}
