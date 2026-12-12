"""End-to-end API and workspace persistence tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from badge.api.app import create_app


def test_full_api_workflow(tmp_path: Path) -> None:
    app = create_app(tmp_path)
    client = TestClient(app)

    # Health check
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Load built-in sample dataset
    ds_resp = client.post("/api/datasets/sample", json={"name": "Auto Demo", "n_rows": 2000})
    assert ds_resp.status_code == 200
    ds_id = ds_resp.json()["id"]

    # Fetch detail & schema
    detail = client.get(f"/api/datasets/{ds_id}")
    assert detail.status_code == 200
    schema = detail.json()["schema"]
    assert len(detail.json()["preview"]) == 25

    # Update schema (e.g., change display banding on vehicle_value)
    updated_cols = []
    for col in schema["columns"]:
        if col["name"] == "vehicle_value":
            col["display_banding"] = {"strategy": "equal_width", "n_bins": 7, "custom_cuts": None}
        updated_cols.append(col)
    put_resp = client.put(f"/api/datasets/{ds_id}/schema", json={"columns": updated_cols})
    assert put_resp.status_code == 200

    # Banding preview
    prev_resp = client.post(
        f"/api/datasets/{ds_id}/banding-preview",
        json={"variable": "vehicle_value"},
    )
    assert prev_resp.status_code == 200
    assert len(prev_resp.json()["bands"]) == 7

    # Column levels for base selection
    lvl_resp = client.get(f"/api/datasets/{ds_id}/levels/region")
    assert lvl_resp.status_code == 200
    assert lvl_resp.json()["recommended_base"] == "Southeast"

    # Fit GLM
    fit_resp = client.post(
        "/api/models/fit",
        json={
            "dataset_id": ds_id,
            "name": "Freq Model A",
            "family": "poisson",
            "link": "auto",
            "target": "claim_count",
            "exposure": "exposure",
            "terms": [
                {"column": "driver_age", "term_type": "linear"},
                {"column": "region", "term_type": "categorical", "base_level": "South"},
                {"column": "bonus_malus", "term_type": "ordinal"},
            ],
            "standardize_numeric": True,
        },
    )
    assert fit_resp.status_code == 200
    model_id = fit_resp.json()["model"]["id"]
    assert fit_resp.json()["base_levels"]["region"] == "South"

    # Rename & retrieve saved model
    ren_resp = client.patch(f"/api/models/{model_id}", json={"name": "Freq Model A (Renamed)"})
    assert ren_resp.status_code == 200
    assert ren_resp.json()["name"] == "Freq Model A (Renamed)"

    # One-way diagnostic endpoint
    ow_resp = client.post(
        "/api/diagnostics/one-way",
        json={"model_id": model_id, "variable": "region"},
    )
    assert ow_resp.status_code == 200
    assert ow_resp.json()["base_level"] == "South"

    # SPA routes return built index.html
    for path in ["/", "/data", "/modeling"]:
        spa = client.get(path)
        assert spa.status_code == 200
        assert "<div id=\"root\">" in spa.text

    # Delete model & dataset cleanly
    assert client.delete(f"/api/models/{model_id}").status_code == 200
    assert client.delete(f"/api/datasets/{ds_id}").status_code == 200
    assert client.get("/api/datasets").json() == []
