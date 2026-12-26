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
  TransformSpec,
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

  saveModel(payload: {
    dataset_id: string;
    name: string;
    description?: string;
    mode: "new" | "overwrite";
    overwrite_model_id?: string | null;
    parent_model_id?: string | null;
  }): Promise<ModelDetailResponse> {
    return request<ModelDetailResponse>("/api/models/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  getDraft(datasetId: string): Promise<ModelDetailResponse> {
    return request<ModelDetailResponse>(
      `/api/models/draft/${encodeURIComponent(datasetId)}`
    );
  },

  getDraftBuilder(
    datasetId: string
  ): Promise<{ dataset_id: string; state: import("./types").DraftBuilderState | null }> {
    return request(`/api/models/draft/${encodeURIComponent(datasetId)}/builder`);
  },

  saveDraftBuilder(
    datasetId: string,
    state: import("./types").DraftBuilderState
  ): Promise<{ status: string }> {
    return request(`/api/models/draft/${encodeURIComponent(datasetId)}/builder`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ state }),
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

  deleteDraft(datasetId: string): Promise<{ status: string; dataset_id: string; id: string }> {
    return request(`/api/models/draft/${encodeURIComponent(datasetId)}`, {
      method: "DELETE",
    });
  },

  oneWayDiagnostic(
    modelId: string,
    variable: string,
    banding?: DisplayBandingSpec | null,
    variant?: { variant_id: string; transform?: TransformSpec | null } | null
  ): Promise<OneWayDiagnosticResponse> {
    return request<OneWayDiagnosticResponse>("/api/diagnostics/one-way", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: modelId,
        variable,
        banding: banding ?? null,
        variant_id: variant?.variant_id ?? null,
        transform: variant?.transform ?? null,
      }),
    });
  },

  oneWayUnivariate(payload: {
    dataset_id: string;
    variable: string;
    target: string;
    exposure?: string | null;
    weight?: string | null;
    banding?: DisplayBandingSpec | null;
    variant_id?: string | null;
    transform?: TransformSpec | null;
    variant_label?: string | null;
  }): Promise<OneWayDiagnosticResponse> {
    return request<OneWayDiagnosticResponse>("/api/diagnostics/one-way-univariate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset_id: payload.dataset_id,
        variable: payload.variable,
        target: payload.target,
        exposure: payload.exposure ?? null,
        weight: payload.weight ?? null,
        banding: payload.banding ?? null,
        variant_id: payload.variant_id ?? null,
        transform: payload.transform ?? null,
        variant_label: payload.variant_label ?? null,
      }),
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
