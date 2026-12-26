"""REST endpoints for GLM diagnostic charts and factor tables."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from badge.data.schema import DisplayBandingSpec
from badge.diagnostics.one_way import compute_one_way_diagnostic, compute_one_way_univariate
from badge.storage.workspace import WorkspaceStore

router = APIRouter(prefix="/api/diagnostics", tags=["diagnostics"])


def _store(request: Request) -> WorkspaceStore:
    return request.app.state.store


class OneWayRequest(BaseModel):
    model_id: str
    variable: str
    banding: DisplayBandingSpec | None = None
    variant_id: str | None = None
    transform: dict[str, Any] | None = None


class OneWayUnivariateRequest(BaseModel):
    dataset_id: str
    variable: str
    target: str
    exposure: str | None = None
    weight: str | None = None
    banding: DisplayBandingSpec | None = None
    variant_id: str | None = None
    transform: dict[str, Any] | None = None
    variant_label: str | None = None


@router.post("/one-way")
def one_way_diagnostic(request: Request, payload: OneWayRequest) -> dict[str, Any]:
    store = _store(request)
    from badge.storage.settings import SettingsStore

    settings = SettingsStore(store.root).load()
    try:
        return compute_one_way_diagnostic(
            store=store,
            model_id=payload.model_id,
            variable=payload.variable,
            banding_override=payload.banding,
            confidence_level=settings.confidence_level,
            variant_id=payload.variant_id,
            transform_override=payload.transform,
        )
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/one-way-univariate")
def one_way_univariate(request: Request, payload: OneWayUnivariateRequest) -> dict[str, Any]:
    """Observed + exposure One-Way without a fitted model."""
    store = _store(request)
    from badge.storage.settings import SettingsStore

    settings = SettingsStore(store.root).load()
    try:
        return compute_one_way_univariate(
            store=store,
            dataset_id=payload.dataset_id,
            variable=payload.variable,
            target=payload.target,
            exposure=payload.exposure,
            weight=payload.weight,
            banding_override=payload.banding,
            confidence_level=settings.confidence_level,
            variant_id=payload.variant_id,
            transform_override=payload.transform,
            variant_label=payload.variant_label,
        )
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
