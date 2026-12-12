import type {
  AppSettings,
  BandingPreviewResponse,
  ColumnLevelsResponse,
  ColumnSchema,
  DatasetDetail,
  DatasetRecord,
  DatasetSchema,
  DisplayBandingSpec,
  ModelDetailResponse,
  ModelRecord,
  ModelSpec,
  OneWayDiagnosticResponse,
  ValidationIssue,
} from "./types";

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch {
      detail = await res.text();
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  listDatasets(): Promise<DatasetRecord[]> {
    return request<DatasetRecord[]>("/api/datasets");
  },

  async uploadDataset(file: File, name?: string): Promise<DatasetRecord> {
    const form = new FormData();
    form.append("file", file);
    if (name) form.append("name", name);
    return request<DatasetRecord>("/api/datasets/upload", {
      method: "POST",
      body: form,
    });
  },

  createSampleDataset(name = "Motor Insurance Portfolio (Sample)", n_rows = 15000): Promise<DatasetRecord> {
    return request<DatasetRecord>("/api/datasets/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, n_rows }),
    });
  },

  getDataset(datasetId: string): Promise<DatasetDetail> {
    return request<DatasetDetail>(`/api/datasets/${datasetId}`);
  },

  updateSchema(datasetId: string, columns: ColumnSchema[]): Promise<DatasetSchema> {
    return request<DatasetSchema>(`/api/datasets/${datasetId}/schema`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ columns }),
    });
  },

  previewBanding(
    datasetId: string,
    variable: string,
    banding?: DisplayBandingSpec | null
  ): Promise<BandingPreviewResponse> {
    return request<BandingPreviewResponse>(`/api/datasets/${datasetId}/banding-preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ variable, banding: banding ?? null }),
    });
  },

  getColumnLevels(datasetId: string, column: string, exposure?: string | null): Promise<ColumnLevelsResponse> {
    const qs = exposure ? `?exposure=${encodeURIComponent(exposure)}` : "";
    return request<ColumnLevelsResponse>(
      `/api/datasets/${datasetId}/levels/${encodeURIComponent(column)}${qs}`
    );
  },

  deleteDataset(datasetId: string): Promise<{ status: string }> {
    return request(`/api/datasets/${datasetId}`, { method: "DELETE" });
  },

  listModels(datasetId?: string): Promise<ModelRecord[]> {
    const qs = datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : "";
    return request<ModelRecord[]>(`/api/models${qs}`);
  },

  validateModel(spec: ModelSpec): Promise<ValidationIssue[]> {
    return request<ValidationIssue[]>("/api/models/validate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spec),
    });
  },

  fitModel(spec: ModelSpec): Promise<ModelDetailResponse> {
    return request<ModelDetailResponse>("/api/models/fit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spec),
    });
  },

  getModel(modelId: string): Promise<ModelDetailResponse> {
    return request<ModelDetailResponse>(`/api/models/${modelId}`);
  },

  renameModel(modelId: string, name: string, description?: string): Promise<ModelRecord> {
    return request<ModelRecord>(`/api/models/${modelId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, description }),
    });
  },

  deleteModel(modelId: string): Promise<{ status: string }> {
    return request(`/api/models/${modelId}`, { method: "DELETE" });
  },

  oneWayDiagnostic(
    modelId: string,
    variable: string,
    banding?: DisplayBandingSpec | null
  ): Promise<OneWayDiagnosticResponse> {
    return request<OneWayDiagnosticResponse>("/api/diagnostics/one-way", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId, variable, banding: banding ?? null }),
    });
  },

  getSettings(): Promise<AppSettings> {
    return request<AppSettings>("/api/settings");
  },

  updateSettings(settings: AppSettings): Promise<AppSettings> {
    const { workspace_path: _wp, ...payload } = settings;
    return request<AppSettings>("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },
};
