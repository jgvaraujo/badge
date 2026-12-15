"""REST endpoints for Data Studio (dataset ingestion, profiling, and schemas)."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

import polars as pl
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

from badge.data.profiler import infer_schema, ingest_bytes, profile_dataset
from badge.data.sample import generate_motor_sample
from badge.data.schema import ColumnSchema, DatasetSchema, DisplayBandingSpec
from badge.diagnostics.one_way import compute_banding_preview
from badge.storage.workspace import DatasetRecord, WorkspaceStore

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


def _store(request: Request) -> WorkspaceStore:
    return request.app.state.store


class SampleRequest(BaseModel):
    name: str = "Motor Insurance Portfolio (Sample)"
    n_rows: int = 15_000


class SchemaUpdateRequest(BaseModel):
    columns: list[ColumnSchema]


class BandingPreviewRequest(BaseModel):
    variable: str
    banding: DisplayBandingSpec | None = None


@router.get("", response_model=list[DatasetRecord])
def list_datasets(request: Request) -> list[DatasetRecord]:
    return _store(request).list_datasets()


@router.post("/upload", response_model=DatasetRecord)
async def upload_dataset(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    name: Annotated[str | None, Form()] = None,
) -> DatasetRecord:
    filename = file.filename or "dataset.csv"
    content = await file.read()
    try:
        df = ingest_bytes(content, filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    dataset_id = uuid.uuid4().hex[:12]
    display_name = (name or filename.rsplit(".", 1)[0]).strip() or "Untitled Dataset"
    schema = infer_schema(df, dataset_id=dataset_id, name=display_name)
    return _store(request).save_dataset(
        df=df,
        name=display_name,
        source_filename=filename,
        schema=schema,
    )


@router.post("/sample", response_model=DatasetRecord)
def create_sample_dataset(
    request: Request,
    payload: SampleRequest | None = None,
) -> DatasetRecord:
    from badge.storage.settings import SettingsStore

    settings = SettingsStore(_store(request).root).load()
    req = payload or SampleRequest(n_rows=settings.sample_n_rows)
    n_rows = max(500, min(req.n_rows, 200_000))
    df = generate_motor_sample(n_rows=n_rows)
    dataset_id = uuid.uuid4().hex[:12]
    schema = infer_schema(df, dataset_id=dataset_id, name=req.name)
    return _store(request).save_dataset(
        df=df,
        name=req.name,
        source_filename="motor_insurance_sample.parquet",
        schema=schema,
    )


@router.get("/{dataset_id}")
def get_dataset_detail(request: Request, dataset_id: str) -> dict[str, Any]:
    store = _store(request)
    try:
        record = store.get_dataset(dataset_id)
        schema = store.get_schema(dataset_id)
        lf = store.scan_dataset(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    profiles = profile_dataset(lf)
    preview_rows = lf.head(25).collect().to_dicts()
    return {
        "dataset": record.model_dump(),
        "schema": schema.model_dump(),
        "profiles": [p.model_dump() for p in profiles],
        "preview": preview_rows,
    }


@router.put("/{dataset_id}/schema", response_model=DatasetSchema)
def update_dataset_schema(
    request: Request,
    dataset_id: str,
    payload: SchemaUpdateRequest,
) -> DatasetSchema:
    store = _store(request)
    try:
        existing = store.get_schema(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    existing_names = {c.name for c in existing.columns}
    incoming_names = {c.name for c in payload.columns}
    if existing_names != incoming_names:
        raise HTTPException(
            status_code=400,
            detail="Schema update must include the exact set of columns present in the raw dataset.",
        )

    healed_columns = []
    for col in payload.columns:
        if col.semantic_type in {"integer", "float"} and not col.can_be_linear:
            healed_columns.append(col.model_copy(update={"can_be_linear": True}))
        else:
            healed_columns.append(col)

    updated = DatasetSchema(
        dataset_id=existing.dataset_id,
        name=existing.name,
        n_rows=existing.n_rows,
        n_cols=existing.n_cols,
        columns=healed_columns,
    )
    store.save_schema(updated)
    return updated


@router.post("/{dataset_id}/banding-preview")
def preview_banding(
    request: Request,
    dataset_id: str,
    payload: BandingPreviewRequest,
) -> dict[str, Any]:
    store = _store(request)
    try:
        return compute_banding_preview(
            store=store,
            dataset_id=dataset_id,
            variable=payload.variable,
            banding_override=payload.banding,
        )
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{dataset_id}/levels/{column}")
def get_column_levels(
    request: Request,
    dataset_id: str,
    column: str,
    exposure: str | None = None,
) -> dict[str, Any]:
    """Return levels ordered by exposure descending (for base-level selection in GLM Studio)."""
    store = _store(request)
    try:
        schema = store.get_schema(dataset_id)
        schema.get_column(column)
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    exp_col = exposure or next((c.name for c in schema.columns if c.role == "exposure"), None)
    cols = list(dict.fromkeys(c for c in [column, exp_col] if c))
    df = store.read_dataset(dataset_id, columns=cols)

    w_expr = (
        pl.col(exp_col).cast(pl.Float64).alias("_w")
        if exp_col and exp_col in df.columns
        else pl.lit(1.0).alias("_w")
    )
    agg = (
        df.select(pl.col(column).cast(pl.String).fill_null("(Missing)").alias("level"), w_expr)
        .group_by("level")
        .agg(pl.len().alias("n_obs"), pl.col("_w").sum().alias("exposure"))
        .sort("exposure", descending=True)
    )
    total_w = float(agg["exposure"].sum()) or 1.0
    levels = [
        {
            "level": str(r["level"]),
            "n_obs": int(r["n_obs"]),
            "exposure": round(float(r["exposure"]), 4),
            "exposure_pct": round(100.0 * float(r["exposure"]) / total_w, 2),
        }
        for r in agg.head(100).iter_rows(named=True)
    ]
    return {
        "column": column,
        "recommended_base": levels[0]["level"] if levels else None,
        "levels": levels,
    }


@router.delete("/{dataset_id}")
def delete_dataset(request: Request, dataset_id: str) -> dict[str, str]:
    store = _store(request)
    try:
        store.get_dataset(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    store.delete_dataset(dataset_id)
    return {"status": "deleted", "id": dataset_id}
