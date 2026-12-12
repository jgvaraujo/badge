"""REST endpoints for workspace-level application settings."""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import Field

from badge.storage.settings import AppSettings, SettingsStore

router = APIRouter(prefix="/api/settings", tags=["settings"])


class SettingsResponse(AppSettings):
    """App settings plus read-only workspace metadata for the UI."""

    workspace_path: str = Field(default="")


def _settings_store(request: Request) -> SettingsStore:
    store = request.app.state.store
    return SettingsStore(store.root)


@router.get("", response_model=SettingsResponse)
def get_settings(request: Request) -> SettingsResponse:
    store = _settings_store(request)
    settings = store.load()
    return SettingsResponse(**settings.model_dump(), workspace_path=str(store.root))


@router.put("", response_model=SettingsResponse)
def update_settings(request: Request, payload: AppSettings) -> SettingsResponse:
    store = _settings_store(request)
    # Ignore any client-sent workspace_path by validating as AppSettings only
    saved = store.save(AppSettings.model_validate(payload.model_dump()))
    return SettingsResponse(**saved.model_dump(), workspace_path=str(store.root))
