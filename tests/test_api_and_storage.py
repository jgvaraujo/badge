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
    for path in ["/", "/data", "/modeling", "/settings"]:
        spa = client.get(path)
        assert spa.status_code == 200
        assert "<div id=\"root\">" in spa.text

    # Settings persistence
    get_s = client.get("/api/settings")
    assert get_s.status_code == 200
    body = get_s.json()
    assert body["sample_n_rows"] == 15000
    assert body["notification_toast_seconds"] == 5
    assert body["workspace_path"]
    assert "pvalue" == body["significance_criterion"]

    put_s = client.put(
        "/api/settings",
        json={
            **{k: v for k, v in body.items() if k != "workspace_path"},
            "sample_n_rows": 5000,
            "confidence_level": 0.99,
            "p_insignificant": 0.15,
            "notification_toast_seconds": 8,
        },
    )
    assert put_s.status_code == 200
    assert put_s.json()["sample_n_rows"] == 5000
    assert put_s.json()["confidence_level"] == 0.99
    assert put_s.json()["notification_toast_seconds"] == 8
    assert (tmp_path / "workspace_settings.json").exists()

    get_s2 = client.get("/api/settings")
    assert get_s2.json()["sample_n_rows"] == 5000
    assert get_s2.json()["p_insignificant"] == 0.15
    assert get_s2.json()["notification_toast_seconds"] == 8

    # Reject non-numeric linear via validate endpoint
    bad = client.post(
        "/api/models/validate",
        json={
            "dataset_id": ds_id,
            "name": "Bad",
            "family": "poisson",
            "link": "auto",
            "target": "claim_count",
            "exposure": "exposure",
            "terms": [{"column": "region", "term_type": "linear"}],
            "standardize_numeric": True,
        },
    )
    assert bad.status_code == 200
    assert any(i["code"] == "non_numeric_linear" for i in bad.json())

    # Fit simple linear continuous term
    fit_lin = client.post(
        "/api/models/fit",
        json={
            "dataset_id": ds_id,
            "name": "Linear Age",
            "family": "poisson",
            "link": "auto",
            "target": "claim_count",
            "exposure": "exposure",
            "terms": [
                {"column": "vehicle_value", "term_type": "linear"},
                {"column": "region", "term_type": "categorical"},
            ],
            "standardize_numeric": True,
        },
    )
    assert fit_lin.status_code == 200
    mid_lin = fit_lin.json()["model"]["id"]
    ow_lin = client.post(
        "/api/diagnostics/one-way",
        json={"model_id": mid_lin, "variable": "vehicle_value"},
    )
    assert ow_lin.status_code == 200
    assert ow_lin.json()["is_modeled"] is True

    # Schema PUT heals can_be_linear for integer/float
    detail = client.get(f"/api/datasets/{ds_id}").json()
    cols = detail["schema"]["columns"]
    for col in cols:
        if col["name"] == "driver_age":
            col["can_be_linear"] = False
            col["semantic_type"] = "integer"
    healed = client.put(f"/api/datasets/{ds_id}/schema", json={"columns": cols})
    assert healed.status_code == 200
    age_col = next(c for c in healed.json()["columns"] if c["name"] == "driver_age")
    assert age_col["can_be_linear"] is True

    # Delete model & dataset cleanly
    assert client.delete(f"/api/models/{model_id}").status_code == 200
    assert client.delete(f"/api/models/{mid_lin}").status_code == 200
    assert client.delete(f"/api/datasets/{ds_id}").status_code == 200
    assert client.get("/api/datasets").json() == []
