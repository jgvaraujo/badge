"""Workspace storage manager combining SQLite index with Parquet/JSON/joblib files."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import polars as pl
from pydantic import BaseModel

from badge.data.schema import DatasetSchema


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class DatasetRecord(BaseModel):
    id: str
    name: str
    source_filename: str
    n_rows: int
    n_cols: int
    created_at: str
    updated_at: str


class ModelRecord(BaseModel):
    id: str
    dataset_id: str
    name: str
    description: str
    family: str
    link: str
    target: str
    exposure: str | None
    weight: str | None
    spec: dict[str, Any]
    metrics: dict[str, Any]
    warnings: list[dict[str, Any]]
    fit_time_ms: float
    parent_model_id: str | None
    created_at: str


class WorkspaceStore:
    """Manages immutable datasets, schemas, and saved GLM models on disk."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.datasets_dir = self.root / "datasets"
        self.models_dir = self.root / "models"
        self.db_path = self.root / "workspace.db"

        self.root.mkdir(parents=True, exist_ok=True)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    n_rows INTEGER NOT NULL,
                    n_cols INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS models (
                    id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    family TEXT NOT NULL,
                    link TEXT NOT NULL,
                    target TEXT NOT NULL,
                    exposure TEXT,
                    weight TEXT,
                    spec_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    fit_time_ms REAL NOT NULL DEFAULT 0.0,
                    parent_model_id TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                );
                """
            )

    # ---- Dataset operations -------------------------------------------------

    def dataset_dir(self, dataset_id: str) -> Path:
        return self.datasets_dir / dataset_id

    def raw_parquet_path(self, dataset_id: str) -> Path:
        return self.dataset_dir(dataset_id) / "raw.parquet"

    def schema_path(self, dataset_id: str) -> Path:
        return self.dataset_dir(dataset_id) / "schema.json"

    def save_dataset(
        self,
        df: pl.DataFrame,
        name: str,
        source_filename: str,
        schema: DatasetSchema,
    ) -> DatasetRecord:
        dataset_id = schema.dataset_id
        d_dir = self.dataset_dir(dataset_id)
        d_dir.mkdir(parents=True, exist_ok=True)

        df.write_parquet(self.raw_parquet_path(dataset_id))
        self.save_schema(schema)

        now = _utc_now_iso()
        record = DatasetRecord(
            id=dataset_id,
            name=name,
            source_filename=source_filename,
            n_rows=df.height,
            n_cols=df.width,
            created_at=now,
            updated_at=now,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets (id, name, source_filename, n_rows, n_cols, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.name,
                    record.source_filename,
                    record.n_rows,
                    record.n_cols,
                    record.created_at,
                    record.updated_at,
                ),
            )
        return record

    def list_datasets(self) -> list[DatasetRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM datasets ORDER BY created_at DESC"
            ).fetchall()
        return [DatasetRecord(**dict(row)) for row in rows]

    def get_dataset(self, dataset_id: str) -> DatasetRecord:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM datasets WHERE id = ?", (dataset_id,)
            ).fetchone()
        if row is None:
            raise FileNotFoundError(f"Dataset '{dataset_id}' not found.")
        return DatasetRecord(**dict(row))

    def delete_dataset(self, dataset_id: str) -> None:
        # Remove dependent model folders first
        for model in self.list_models(dataset_id=dataset_id):
            m_dir = self.model_dir(model.id)
            if m_dir.exists():
                shutil.rmtree(m_dir)

        with self._connect() as conn:
            conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))

        d_dir = self.dataset_dir(dataset_id)
        if d_dir.exists():
            shutil.rmtree(d_dir)

    def scan_dataset(self, dataset_id: str) -> pl.LazyFrame:
        path = self.raw_parquet_path(dataset_id)
        if not path.exists():
            raise FileNotFoundError(f"Raw Parquet for dataset '{dataset_id}' not found.")
        return pl.scan_parquet(path)

    def read_dataset(self, dataset_id: str, columns: list[str] | None = None) -> pl.DataFrame:
        path = self.raw_parquet_path(dataset_id)
        if not path.exists():
            raise FileNotFoundError(f"Raw Parquet for dataset '{dataset_id}' not found.")
        return pl.read_parquet(path, columns=columns)

    def get_schema(self, dataset_id: str) -> DatasetSchema:
        path = self.schema_path(dataset_id)
        if not path.exists():
            raise FileNotFoundError(f"Schema for dataset '{dataset_id}' not found.")
        return DatasetSchema.model_validate_json(path.read_text(encoding="utf-8"))

    def save_schema(self, schema: DatasetSchema) -> None:
        d_dir = self.dataset_dir(schema.dataset_id)
        d_dir.mkdir(parents=True, exist_ok=True)
        self.schema_path(schema.dataset_id).write_text(
            schema.model_dump_json(indent=2),
            encoding="utf-8",
        )
        with self._connect() as conn:
            conn.execute(
                "UPDATE datasets SET updated_at = ? WHERE id = ?",
                (_utc_now_iso(), schema.dataset_id),
            )

    # ---- Model operations ---------------------------------------------------

    def model_dir(self, model_id: str) -> Path:
        return self.models_dir / model_id

    def model_spec_path(self, model_id: str) -> Path:
        return self.model_dir(model_id) / "spec.json"

    def model_artifact_path(self, model_id: str) -> Path:
        return self.model_dir(model_id) / "artifact.joblib"

    def model_predictions_path(self, model_id: str) -> Path:
        return self.model_dir(model_id) / "predictions.parquet"

    @staticmethod
    def draft_model_id(dataset_id: str) -> str:
        """Stable id for the per-dataset fitted draft (excluded from list_models)."""
        return f"draft__{dataset_id}"

    @staticmethod
    def is_draft_id(model_id: str) -> bool:
        return model_id.startswith("draft__")

    def draft_builder_path(self, dataset_id: str) -> Path:
        d = self.root / "drafts" / dataset_id
        d.mkdir(parents=True, exist_ok=True)
        return d / "builder.json"

    def save_draft_builder(self, dataset_id: str, state: dict[str, Any]) -> None:
        path = self.draft_builder_path(dataset_id)
        path.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")

    def load_draft_builder(self, dataset_id: str) -> dict[str, Any] | None:
        path = self.draft_builder_path(dataset_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def clear_draft_builder(self, dataset_id: str) -> None:
        path = self.draft_builder_path(dataset_id)
        if path.exists():
            path.unlink()

    def save_model(
        self,
        *,
        dataset_id: str,
        name: str,
        description: str,
        family: str,
        link: str,
        target: str,
        exposure: str | None,
        weight: str | None,
        spec: dict[str, Any],
        metrics: dict[str, Any],
        warnings: list[dict[str, Any]],
        fit_time_ms: float,
        artifact: Any,
        predictions: pl.DataFrame,
        parent_model_id: str | None = None,
        model_id: str | None = None,
        replace_existing: bool = False,
    ) -> ModelRecord:
        mid = model_id or uuid.uuid4().hex[:12]
        m_dir = self.model_dir(mid)
        m_dir.mkdir(parents=True, exist_ok=True)

        self.model_spec_path(mid).write_text(
            json.dumps(spec, indent=2, default=str),
            encoding="utf-8",
        )
        joblib.dump(artifact, self.model_artifact_path(mid), compress=3)
        predictions.write_parquet(self.model_predictions_path(mid))

        now = _utc_now_iso()
        # Preserve created_at on overwrite when possible
        created_at = now
        if replace_existing:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT created_at FROM models WHERE id = ?", (mid,)
                ).fetchone()
                if row is not None:
                    created_at = str(row["created_at"])
                conn.execute("DELETE FROM models WHERE id = ?", (mid,))

        record = ModelRecord(
            id=mid,
            dataset_id=dataset_id,
            name=name,
            description=description,
            family=family,
            link=link,
            target=target,
            exposure=exposure,
            weight=weight,
            spec=spec,
            metrics=metrics,
            warnings=warnings,
            fit_time_ms=fit_time_ms,
            parent_model_id=parent_model_id,
            created_at=created_at,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO models (
                    id, dataset_id, name, description, family, link, target,
                    exposure, weight, spec_json, metrics_json, warnings_json,
                    fit_time_ms, parent_model_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.dataset_id,
                    record.name,
                    record.description,
                    record.family,
                    record.link,
                    record.target,
                    record.exposure,
                    record.weight,
                    json.dumps(record.spec, default=str),
                    json.dumps(record.metrics, default=str),
                    json.dumps(record.warnings, default=str),
                    record.fit_time_ms,
                    record.parent_model_id,
                    record.created_at,
                ),
            )
        return record

    def unique_model_name(
        self,
        dataset_id: str,
        name: str,
        *,
        exclude_id: str | None = None,
    ) -> str:
        """Return name, or «name (1)», «name (2)», … if already taken in the dataset."""
        base = name.strip() or "Modelo"
        taken = {
            m.name
            for m in self.list_models(dataset_id=dataset_id)
            if not self.is_draft_id(m.id) and m.id != exclude_id
        }
        if base not in taken:
            return base
        idx = 1
        while f"{base} ({idx})" in taken:
            idx += 1
        return f"{base} ({idx})"

    def next_default_model_name(self, dataset_id: str) -> str:
        """Return the next «Modelo n» name for this dataset (n is incremental)."""
        max_n = 0
        pattern = re.compile(r"^Modelo\s+(\d+)$", re.IGNORECASE)
        for model in self.list_models(dataset_id=dataset_id):
            if self.is_draft_id(model.id):
                continue
            match = pattern.fullmatch(model.name.strip())
            if match:
                max_n = max(max_n, int(match.group(1)))
        return f"Modelo {max_n + 1}"

    def resolve_saved_model_name(self, dataset_id: str, name: str) -> str:
        """Map the default draft label «Rascunho» to an incremental «Modelo n»."""
        trimmed = name.strip()
        if not trimmed or trimmed == "Rascunho":
            return self.next_default_model_name(dataset_id)
        return trimmed

    def promote_draft(
        self,
        *,
        dataset_id: str,
        name: str,
        description: str = "",
        overwrite_model_id: str | None = None,
        parent_model_id: str | None = None,
    ) -> ModelRecord:
        """Copy fitted draft artifacts into a permanent (or overwritten) model.

        Removes the fitted draft and builder state afterward so the UI returns
        to «criar rascunho» (intercept-only until the user adds predictors).
        """
        draft_id = self.draft_model_id(dataset_id)
        draft = self.get_model(draft_id)
        artifact = self.load_model_artifact(draft_id)
        predictions = self.scan_predictions(draft_id).collect()
        target_id = overwrite_model_id or uuid.uuid4().hex[:12]
        final_name = (
            name.strip()
            if overwrite_model_id
            else self.unique_model_name(dataset_id, name)
        )
        record = self.save_model(
            dataset_id=dataset_id,
            name=final_name,
            description=description,
            family=draft.family,
            link=draft.link,
            target=draft.target,
            exposure=draft.exposure,
            weight=draft.weight,
            spec=draft.spec,
            metrics=draft.metrics,
            warnings=draft.warnings,
            fit_time_ms=draft.fit_time_ms,
            artifact=artifact,
            predictions=predictions,
            parent_model_id=parent_model_id if parent_model_id is not None else draft.parent_model_id,
            model_id=target_id,
            replace_existing=overwrite_model_id is not None,
        )
        try:
            self.delete_model(draft_id)
        except FileNotFoundError:
            pass
        self.clear_draft_builder(dataset_id)
        return record

    def _row_to_model_record(self, row: sqlite3.Row) -> ModelRecord:
        d = dict(row)
        return ModelRecord(
            id=d["id"],
            dataset_id=d["dataset_id"],
            name=d["name"],
            description=d["description"],
            family=d["family"],
            link=d["link"],
            target=d["target"],
            exposure=d["exposure"],
            weight=d["weight"],
            spec=json.loads(d["spec_json"]),
            metrics=json.loads(d["metrics_json"]),
            warnings=json.loads(d["warnings_json"]),
            fit_time_ms=float(d["fit_time_ms"]),
            parent_model_id=d["parent_model_id"],
            created_at=d["created_at"],
        )

    def list_models(self, dataset_id: str | None = None) -> list[ModelRecord]:
        with self._connect() as conn:
            if dataset_id is not None:
                rows = conn.execute(
                    "SELECT * FROM models WHERE dataset_id = ? ORDER BY created_at DESC",
                    (dataset_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM models ORDER BY created_at DESC"
                ).fetchall()
        records = [self._row_to_model_record(r) for r in rows]
        # Draft first (if present), then other models by created_at desc (already ordered)
        drafts = [m for m in records if self.is_draft_id(m.id)]
        saved = [m for m in records if not self.is_draft_id(m.id)]
        return drafts + saved

    def get_model(self, model_id: str) -> ModelRecord:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM models WHERE id = ?", (model_id,)
            ).fetchone()
        if row is None:
            raise FileNotFoundError(f"Model '{model_id}' not found.")
        return self._row_to_model_record(row)

    def rename_model(self, model_id: str, name: str, description: str | None = None) -> ModelRecord:
        with self._connect() as conn:
            if description is not None:
                conn.execute(
                    "UPDATE models SET name = ?, description = ? WHERE id = ?",
                    (name, description, model_id),
                )
            else:
                conn.execute(
                    "UPDATE models SET name = ? WHERE id = ?",
                    (name, model_id),
                )
        return self.get_model(model_id)

    def delete_model(self, model_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
        m_dir = self.model_dir(model_id)
        if m_dir.exists():
            shutil.rmtree(m_dir)

    def load_model_artifact(self, model_id: str) -> Any:
        path = self.model_artifact_path(model_id)
        if not path.exists():
            raise FileNotFoundError(f"Model artifact for '{model_id}' not found.")
        return joblib.load(path)

    def scan_predictions(self, model_id: str) -> pl.LazyFrame:
        path = self.model_predictions_path(model_id)
        if not path.exists():
            raise FileNotFoundError(f"Predictions for model '{model_id}' not found.")
        return pl.scan_parquet(path)
