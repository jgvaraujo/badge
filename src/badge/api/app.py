"""FastAPI application factory serving REST endpoints and bundled React SPA."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from badge.api.datasets import router as datasets_router
from badge.api.diagnostics import router as diagnostics_router
from badge.api.models import router as models_router
from badge.api.settings import router as settings_router
from badge.storage.workspace import WorkspaceStore

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(workspace: Path | str = ".badge_workspace") -> FastAPI:
    app = FastAPI(
        title="Badge — Actuarial Data & GLM Studio",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8765",
            "http://127.0.0.1:8765",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    store = WorkspaceStore(Path(workspace))
    app.state.store = store

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "version": "0.1.0",
            "workspace": str(store.root),
        }

    app.include_router(datasets_router)
    app.include_router(models_router)
    app.include_router(diagnostics_router)
    app.include_router(settings_router)

    assets_dir = STATIC_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    index_file = STATIC_DIR / "index.html"

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            return HTMLResponse(status_code=404, content="API endpoint not found")
        candidate = STATIC_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        if index_file.is_file():
            return FileResponse(index_file)
        return HTMLResponse(
            content=(
                "<html><body style='font-family:sans-serif;padding:2rem'>"
                "<h2>Badge API is running</h2>"
                "<p>Frontend static bundle is not built yet. "
                "Build <code>frontend/</code> into <code>src/badge/static/</code>.</p>"
                "</body></html>"
            )
        )

    return app
