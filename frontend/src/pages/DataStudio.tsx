import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  ArrowRight,
  ArrowUp,
  Check,
  Database,
  FileSpreadsheet,
  Save,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import { api } from "../api";
import { PlotlyChart } from "../components/PlotlyChart";
import type {
  BandingPreviewResponse,
  BandingStrategy,
  ColumnProfile,
  ColumnRole,
  ColumnSchema,
  DatasetDetail,
  DatasetRecord,
  SemanticType,
} from "../types";

interface DataStudioProps {
  datasets: DatasetRecord[];
  activeDatasetId: string | null;
  onSelectDataset: (id: string) => void;
  onDatasetsChanged: (selectId?: string) => Promise<void>;
  onGoToModeling: () => void;
  sampleNRows?: number;
  /** Called after schema is persisted so GLM Studio can reload types. */
  onSchemaSaved?: () => void;
}

function healColumnPatch(current: ColumnSchema, patch: Partial<ColumnSchema>): ColumnSchema {
  const next = { ...current, ...patch };
  if (next.semantic_type === "integer" || next.semantic_type === "float") {
    next.can_be_linear = true;
    if (!next.display_banding) {
      next.display_banding = { strategy: "exposure_quantile", n_bins: 10, custom_cuts: null };
    }
  }
  return next;
}

export function DataStudio({
  datasets,
  activeDatasetId,
  onSelectDataset,
  onDatasetsChanged,
  onGoToModeling,
  sampleNRows = 15000,
  onSchemaSaved,
}: DataStudioProps) {
  const [detail, setDetail] = useState<DatasetDetail | null>(null);
  const [columns, setColumns] = useState<ColumnSchema[]>([]);
  const [dirty, setDirty] = useState(false);
  const [selectedColName, setSelectedColName] = useState<string | null>(null);
  const [bandingPreview, setBandingPreview] = useState<BandingPreviewResponse | null>(null);
  const [customCutsDraft, setCustomCutsDraft] = useState("");
  const [subTab, setSubTab] = useState<"schema" | "preview">("schema");

  const [busy, setBusy] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const columnsRef = useRef(columns);
  const dirtyRef = useRef(dirty);
  const activeIdRef = useRef(activeDatasetId);
  const onSchemaSavedRef = useRef(onSchemaSaved);
  const saveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    columnsRef.current = columns;
    dirtyRef.current = dirty;
    activeIdRef.current = activeDatasetId;
    onSchemaSavedRef.current = onSchemaSaved;
  }, [columns, dirty, activeDatasetId, onSchemaSaved]);

  useEffect(() => {
    if (!activeDatasetId) {
      setDetail(null);
      setColumns([]);
      setSelectedColName(null);
      return;
    }
    let cancelled = false;
    setError(null);
    api
      .getDataset(activeDatasetId)
      .then((res) => {
        if (cancelled) return;
        setDetail(res);
        setColumns(res.schema.columns);
        setDirty(false);
        const firstFeature =
          res.schema.columns.find((c) => c.role === "feature") ?? res.schema.columns[0];
        setSelectedColName(firstFeature?.name ?? null);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, [activeDatasetId]);

  const selectedCol = useMemo(
    () => columns.find((c) => c.name === selectedColName) ?? null,
    [columns, selectedColName]
  );

  const profilesByName = useMemo(() => {
    const map: Record<string, ColumnProfile> = {};
    for (const p of detail?.profiles ?? []) {
      map[p.name] = p;
    }
    return map;
  }, [detail]);

  const selectedProfile = selectedColName ? profilesByName[selectedColName] ?? null : null;

  useEffect(() => {
    if (!activeDatasetId || !selectedCol) {
      setBandingPreview(null);
      return;
    }
    setCustomCutsDraft(selectedCol.display_banding?.custom_cuts?.join(", ") ?? "");
    let cancelled = false;
    api
      .previewBanding(activeDatasetId, selectedCol.name, selectedCol.display_banding ?? null)
      .then((res) => {
        if (!cancelled) setBandingPreview(res);
      })
      .catch(() => {
        if (!cancelled) setBandingPreview(null);
      });
    return () => {
      cancelled = true;
    };
  }, [
    activeDatasetId,
    selectedCol?.name,
    selectedCol?.semantic_type,
    selectedCol?.display_banding?.strategy,
    selectedCol?.display_banding?.n_bins,
    selectedCol?.display_banding?.custom_cuts?.join(","),
    selectedCol?.ordinal_order?.join(","),
  ]);

  const persistSchema = async (cols: ColumnSchema[], datasetId: string) => {
    setSaving(true);
    setError(null);
    try {
      await api.updateSchema(datasetId, cols);
      setDirty(false);
      dirtyRef.current = false;
      setSavedNotice(true);
      setTimeout(() => setSavedNotice(false), 2500);
      onSchemaSaved?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const scheduleAutoSave = (nextColumns: ColumnSchema[]) => {
    if (!activeDatasetId) return;
    if (saveTimerRef.current) clearTimeout(saveTimerRef.current);
    saveTimerRef.current = setTimeout(() => {
      persistSchema(nextColumns, activeDatasetId).catch(() => {});
    }, 400);
  };

  // Flush pending schema edits when leaving Data Studio so GLM sees the latest types
  useEffect(() => {
    return () => {
      if (saveTimerRef.current) clearTimeout(saveTimerRef.current);
      if (dirtyRef.current && activeIdRef.current) {
        void api.updateSchema(activeIdRef.current, columnsRef.current).then(() => {
          onSchemaSavedRef.current?.();
        });
      }
    };
  }, []);

  const updateCol = (name: string, patch: Partial<ColumnSchema>) => {
    setDirty(true);
    setSavedNotice(false);
    setColumns((prev) => {
      const nextColumns = prev.map((c) => {
        if (c.name !== name) return c;
        const next = healColumnPatch(c, patch);
        if (next.semantic_type === "ordinal" && (!next.ordinal_order || next.ordinal_order.length === 0)) {
          const prof = profilesByName[name];
          if (prof) {
            next.ordinal_order = prof.top_values.map((t) => t.value);
          }
        }
        return next;
      });
      scheduleAutoSave(nextColumns);
      return nextColumns;
    });
  };

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const rec = await api.uploadDataset(file);
      await onDatasetsChanged(rec.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleLoadSample = async () => {
    setBusy(true);
    setError(null);
    try {
      const rec = await api.createSampleDataset(
        "Motor Insurance Portfolio (Sample)",
        sampleNRows
      );
      await onDatasetsChanged(rec.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSaveSchema = async () => {
    if (!activeDatasetId) return;
    if (saveTimerRef.current) clearTimeout(saveTimerRef.current);
    await persistSchema(columns, activeDatasetId);
  };

  const handleDeleteDataset = async (id: string) => {
    setError(null);
    try {
      await api.deleteDataset(id);
      await onDatasetsChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const moveOrdinalLevel = (colName: string, index: number, direction: -1 | 1) => {
    const col = columns.find((c) => c.name === colName);
    if (!col?.ordinal_order) return;
    const nextOrder = [...col.ordinal_order];
    const target = index + direction;
    if (target < 0 || target >= nextOrder.length) return;
    [nextOrder[index], nextOrder[target]] = [nextOrder[target], nextOrder[index]];
    updateCol(colName, { ordinal_order: nextOrder });
  };

  const targetCol = columns.find((c) => c.role === "target")?.name ?? "—";
  const exposureCol = columns.find((c) => c.role === "exposure")?.name ?? "—";

  return (
    <div className="mx-auto grid max-w-[1600px] grid-cols-1 gap-5 p-5 lg:grid-cols-12">
      {/* Left Sidebar: Workspace Datasets */}
      <aside className="space-y-4 lg:col-span-3">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Datasets no Workspace</h2>
            <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-600">
              {datasets.length}
            </span>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept=".parquet,.pq,.csv,.tsv"
            className="hidden"
            onChange={(e) => handleUpload(e.target.files?.[0])}
          />

          <div className="space-y-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => fileInputRef.current?.click()}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-indigo-700 disabled:opacity-50"
            >
              <Upload className="h-4 w-4" />
              Importar Parquet / CSV
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={handleLoadSample}
              className="flex w-full items-center justify-center gap-2 rounded-lg border border-indigo-200 bg-indigo-50/70 px-3 py-2 text-xs font-semibold text-indigo-700 transition hover:bg-indigo-100 disabled:opacity-50"
            >
              <Sparkles className="h-4 w-4" />
              Carregar Exemplo Auto (15k)
            </button>
          </div>

          <div className="mt-4 space-y-1.5">
            {datasets.length === 0 ? (
              <p className="rounded-lg border border-dashed border-slate-200 p-4 text-center text-xs text-slate-500">
                Nenhum dataset ainda. Importe um arquivo Parquet/CSV ou carregue o exemplo atuarial acima.
              </p>
            ) : (
              datasets.map((ds) => {
                const active = ds.id === activeDatasetId;
                return (
                  <div
                    key={ds.id}
                    className={`group flex items-center justify-between rounded-lg border px-3 py-2 transition ${
                      active
                        ? "border-indigo-300 bg-indigo-50/70"
                        : "border-transparent hover:border-slate-200 hover:bg-slate-50"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => onSelectDataset(ds.id)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="truncate text-xs font-semibold text-slate-900">{ds.name}</div>
                      <div className="mt-0.5 text-[11px] tabular-nums text-slate-500">
                        {ds.n_rows.toLocaleString("pt-BR")} linhas · {ds.n_cols} colunas
                      </div>
                    </button>
                    <button
                      type="button"
                      title="Excluir dataset"
                      onClick={() => handleDeleteDataset(ds.id)}
                      className="ml-2 rounded p-1 text-slate-400 opacity-0 transition hover:bg-red-50 hover:text-red-600 group-hover:opacity-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                );
              })
            )}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-slate-900 p-4 text-slate-100 shadow-xs">
          <div className="text-xs font-semibold uppercase tracking-wide text-indigo-300">
            Data Studio · Polars Engine
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
            Seus dados brutos permanecem na escala original em{" "}
            <code className="rounded bg-slate-800 px-1 text-indigo-200">raw.parquet</code>. As faixas
            definidas aqui servem apenas para exibição e inspeção gráfica.
          </p>
        </div>
      </aside>

      {/* Main Content */}
      <section className="space-y-4 lg:col-span-9">
        {error && (
          <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs font-medium text-red-700">
            {error}
          </div>
        )}

        {!detail ? (
          <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white py-20 text-center">
            <Database className="h-10 w-10 text-slate-300" />
            <h3 className="mt-3 text-base font-semibold text-slate-800">
              Comece no Data Studio
            </h3>
            <p className="mt-1 max-w-md text-xs text-slate-500">
              Importe seu portfólio em Parquet/CSV ou carregue o portfólio sintético de seguro auto para
              tipar variáveis, configurar faixas de exibição e seguir para o GLM Studio.
            </p>
            <button
              type="button"
              disabled={busy}
              onClick={handleLoadSample}
              className="mt-4 inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
            >
              <Sparkles className="h-4 w-4" />
              Carregar Portfólio Exemplo (15.000 apólices)
            </button>
          </div>
        ) : (
          <>
            {/* Top summary & action bar */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-xs">
              <div>
                <h2 className="text-base font-bold text-slate-900">{detail.dataset.name}</h2>
                <div className="mt-0.5 flex flex-wrap gap-3 text-xs text-slate-500 tabular-nums">
                  <span>{detail.dataset.n_rows.toLocaleString("pt-BR")} linhas</span>
                  <span>·</span>
                  <span>{detail.dataset.n_cols} colunas</span>
                  <span>·</span>
                  <span>
                    Target: <strong className="text-slate-700">{targetCol}</strong>
                  </span>
                  <span>·</span>
                  <span>
                    Exposição: <strong className="text-slate-700">{exposureCol}</strong>
                  </span>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={!dirty || saving}
                  onClick={handleSaveSchema}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition ${
                    dirty
                      ? "bg-emerald-600 text-white hover:bg-emerald-700"
                      : savedNotice
                        ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                        : "bg-slate-100 text-slate-400"
                  }`}
                >
                  {savedNotice ? <Check className="h-4 w-4" /> : <Save className="h-4 w-4" />}
                  {saving ? "Salvando..." : savedNotice ? "Schema Salvo" : "Salvar Schema"}
                </button>
                <button
                  type="button"
                  onClick={async () => {
                    if (dirty) await handleSaveSchema();
                    onGoToModeling();
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-2 text-xs font-semibold text-white transition hover:bg-slate-800"
                >
                  Ir para GLM Studio
                  <ArrowRight className="h-4 w-4" />
                </button>
              </div>
            </div>

            {/* Sub-tabs: Schema vs Preview */}
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => setSubTab("schema")}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  subTab === "schema"
                    ? "bg-white text-indigo-700 shadow-xs ring-1 ring-slate-200"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                Tipagem & Faixas de Exibição
              </button>
              <button
                type="button"
                onClick={() => setSubTab("preview")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  subTab === "preview"
                    ? "bg-white text-indigo-700 shadow-xs ring-1 ring-slate-200"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                <FileSpreadsheet className="h-3.5 w-3.5" />
                Amostra dos Dados Originais (25 linhas)
              </button>
            </div>

            {subTab === "schema" ? (
              <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
                {/* Schema Table */}
                <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs xl:col-span-7">
                  <div className="overflow-x-auto">
                    <table className="min-w-full divide-y divide-slate-200 text-xs">
                      <thead className="bg-slate-50 text-slate-600">
                        <tr>
                          <th className="px-3 py-2 text-left font-semibold">Variável</th>
                          <th className="px-3 py-2 text-left font-semibold">Tipo Semântico</th>
                          <th className="px-3 py-2 text-left font-semibold">Papel</th>
                          <th className="px-3 py-2 text-right font-semibold">Nulos</th>
                          <th className="px-3 py-2 text-right font-semibold">Únicos</th>
                          <th className="px-3 py-2 text-right font-semibold">Min / Max</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 tabular-nums">
                        {columns.map((col) => {
                          const prof = profilesByName[col.name];
                          const selected = col.name === selectedColName;
                          return (
                            <tr
                              key={col.name}
                              onClick={() => setSelectedColName(col.name)}
                              className={`cursor-pointer transition ${
                                selected ? "bg-indigo-50/70" : "hover:bg-slate-50"
                              }`}
                            >
                              <td className="px-3 py-2">
                                <div className="font-semibold text-slate-900">{col.name}</div>
                                <div className="text-[10px] font-mono text-slate-400">{col.raw_dtype}</div>
                              </td>
                              <td className="px-3 py-2" onClick={(e) => e.stopPropagation()}>
                                <select
                                  value={col.semantic_type}
                                  onChange={(e) =>
                                    updateCol(col.name, {
                                      semantic_type: e.target.value as SemanticType,
                                    })
                                  }
                                  className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-800"
                                >
                                  <option value="categorical">Categórica</option>
                                  <option value="ordinal">Ordenada (Ordinal)</option>
                                  <option value="integer">Inteira</option>
                                  <option value="float">Float (Contínua)</option>
                                </select>
                              </td>
                              <td className="px-3 py-2" onClick={(e) => e.stopPropagation()}>
                                <select
                                  value={col.role}
                                  onChange={(e) =>
                                    updateCol(col.name, { role: e.target.value as ColumnRole })
                                  }
                                  className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs text-slate-800"
                                >
                                  <option value="feature">Feature</option>
                                  <option value="target">Target</option>
                                  <option value="exposure">Exposição</option>
                                  <option value="weight">Peso</option>
                                  <option value="ignored">Ignorada</option>
                                </select>
                              </td>
                              <td className="px-3 py-2 text-right text-slate-600">
                                {prof ? `${prof.null_pct.toFixed(1)}%` : "—"}
                              </td>
                              <td className="px-3 py-2 text-right text-slate-700">
                                {prof ? prof.n_unique.toLocaleString("pt-BR") : "—"}
                              </td>
                              <td className="px-3 py-2 text-right text-slate-500">
                                {prof && prof.min_value !== null && prof.max_value !== null
                                  ? `${Number(prof.min_value).toLocaleString("pt-BR", { maximumFractionDigits: 1 })} – ${Number(prof.max_value).toLocaleString("pt-BR", { maximumFractionDigits: 1 })}`
                                  : "—"}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Variable Inspector & Display Banding Panel */}
                <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-4 shadow-xs xl:col-span-5">
                  {selectedCol ? (
                    <>
                      <div className="flex items-start justify-between border-b border-slate-100 pb-3">
                        <div>
                          <div className="text-xs font-medium text-indigo-600">Inspetor de Variável</div>
                          <h3 className="text-base font-bold text-slate-900">{selectedCol.name}</h3>
                        </div>
                        <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
                          {selectedCol.semantic_type}
                        </span>
                      </div>

                      {/* Quick stats */}
                      {selectedProfile && selectedProfile.mean_value !== null && (
                        <div className="grid grid-cols-3 gap-2 rounded-lg bg-slate-50 p-2.5 text-center text-xs tabular-nums">
                          <div>
                            <div className="text-[10px] text-slate-500">Média</div>
                            <div className="font-semibold text-slate-900">
                              {selectedProfile.mean_value.toLocaleString("pt-BR", { maximumFractionDigits: 2 })}
                            </div>
                          </div>
                          <div>
                            <div className="text-[10px] text-slate-500">Mediana</div>
                            <div className="font-semibold text-slate-900">
                              {selectedProfile.median_value?.toLocaleString("pt-BR", { maximumFractionDigits: 2 }) ?? "—"}
                            </div>
                          </div>
                          <div>
                            <div className="text-[10px] text-slate-500">Desvio Padrão</div>
                            <div className="font-semibold text-slate-900">
                              {selectedProfile.std_value?.toLocaleString("pt-BR", { maximumFractionDigits: 2 }) ?? "—"}
                            </div>
                          </div>
                        </div>
                      )}

                      {/* Numeric Display-Only Banding Editor */}
                      {(selectedCol.semantic_type === "integer" ||
                        selectedCol.semantic_type === "float") && (
                        <div className="space-y-2.5 rounded-lg border border-indigo-100 bg-indigo-50/40 p-3">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-semibold text-indigo-950">
                              Faixas de Exibição (Display-Only)
                            </span>
                            <span className="text-[10px] font-medium text-indigo-700">
                              Não altera valores no GLM
                            </span>
                          </div>
                          <div className="grid grid-cols-2 gap-2">
                            <div>
                              <label className="mb-1 block text-[11px] font-medium text-slate-600">
                                Estratégia
                              </label>
                              <select
                                value={selectedCol.display_banding?.strategy ?? "exposure_quantile"}
                                onChange={(e) =>
                                  updateCol(selectedCol.name, {
                                    display_banding: {
                                      strategy: e.target.value as BandingStrategy,
                                      n_bins: selectedCol.display_banding?.n_bins ?? 10,
                                      custom_cuts: selectedCol.display_banding?.custom_cuts ?? null,
                                    },
                                  })
                                }
                                className="w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 text-xs"
                              >
                                <option value="exposure_quantile">Quantis por Exposição</option>
                                <option value="quantile">Quantis Simples</option>
                                <option value="equal_width">Largura Igual</option>
                                <option value="exact">Valores Exatos</option>
                                <option value="custom">Cortes Manuais</option>
                              </select>
                            </div>
                            {selectedCol.display_banding?.strategy !== "exact" &&
                              selectedCol.display_banding?.strategy !== "custom" && (
                                <div>
                                  <label className="mb-1 block text-[11px] font-medium text-slate-600">
                                    Nº de Faixas ({selectedCol.display_banding?.n_bins ?? 10})
                                  </label>
                                  <input
                                    type="range"
                                    min={2}
                                    max={25}
                                    value={selectedCol.display_banding?.n_bins ?? 10}
                                    onChange={(e) =>
                                      updateCol(selectedCol.name, {
                                        display_banding: {
                                          strategy:
                                            selectedCol.display_banding?.strategy ?? "exposure_quantile",
                                          n_bins: Number(e.target.value),
                                          custom_cuts: null,
                                        },
                                      })
                                    }
                                    className="mt-1.5 w-full accent-indigo-600"
                                  />
                                </div>
                              )}
                          </div>

                          {selectedCol.display_banding?.strategy === "custom" && (
                            <div>
                              <label className="mb-1 block text-[11px] font-medium text-slate-600">
                                Cortes (separados por vírgula, escala original)
                              </label>
                              <div className="flex gap-1.5">
                                <input
                                  type="text"
                                  value={customCutsDraft}
                                  onChange={(e) => setCustomCutsDraft(e.target.value)}
                                  placeholder="ex: 25, 35, 45, 60"
                                  className="flex-1 rounded-md border border-slate-300 bg-white px-2 py-1 text-xs"
                                />
                                <button
                                  type="button"
                                  onClick={() => {
                                    const parsed = customCutsDraft
                                      .split(/[,;\s]+/)
                                      .map((s) => Number(s.trim()))
                                      .filter((n) => Number.isFinite(n));
                                    updateCol(selectedCol.name, {
                                      display_banding: {
                                        strategy: "custom",
                                        n_bins: Math.max(2, parsed.length + 1),
                                        custom_cuts: parsed.length > 0 ? parsed : null,
                                      },
                                    });
                                  }}
                                  className="rounded-md bg-indigo-600 px-2.5 py-1 text-xs font-semibold text-white hover:bg-indigo-700"
                                >
                                  Aplicar
                                </button>
                              </div>
                            </div>
                          )}
                        </div>
                      )}

                      {/* Ordinal Order Editor */}
                      {selectedCol.semantic_type === "ordinal" && selectedCol.ordinal_order && (
                        <div className="space-y-2 rounded-lg border border-slate-200 bg-slate-50 p-3">
                          <div className="text-xs font-semibold text-slate-800">
                            Ordem dos Níveis (Ordinal)
                          </div>
                          <div className="max-h-40 space-y-1 overflow-y-auto">
                            {selectedCol.ordinal_order.map((lvl, idx) => (
                              <div
                                key={lvl}
                                className="flex items-center justify-between rounded bg-white px-2 py-1 text-xs ring-1 ring-slate-200"
                              >
                                <span className="font-medium text-slate-800">
                                  {idx + 1}. {lvl}
                                </span>
                                <div className="flex gap-1">
                                  <button
                                    type="button"
                                    onClick={() => moveOrdinalLevel(selectedCol.name, idx, -1)}
                                    className="rounded p-0.5 text-slate-500 hover:bg-slate-100"
                                  >
                                    <ArrowUp className="h-3.5 w-3.5" />
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => moveOrdinalLevel(selectedCol.name, idx, 1)}
                                    className="rounded p-0.5 text-slate-500 hover:bg-slate-100"
                                  >
                                    <ArrowDown className="h-3.5 w-3.5" />
                                  </button>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Live Distribution / Banding Preview Chart */}
                      {bandingPreview && bandingPreview.bands.length > 0 && (
                        <div>
                          <div className="mb-1 text-xs font-semibold text-slate-700">
                            Distribuição por Exposição ({bandingPreview.bands.length} faixas/níveis)
                          </div>
                          <PlotlyChart
                            className="h-56 w-full"
                            data={[
                              {
                                type: "bar",
                                x: bandingPreview.bands.map((b) => b.label),
                                y: bandingPreview.bands.map((b) => b.exposure),
                                marker: { color: "#4f46e5", opacity: 0.8 },
                                customdata: bandingPreview.bands.map((b) => [b.exposure_pct, b.n_obs]),
                                hovertemplate:
                                  "%{x}<br>Exposição: %{y:,.1f} (%{customdata[0]:.1f}%)<br>Obs: %{customdata[1]:,}<extra></extra>",
                              },
                            ]}
                            layout={{
                              margin: { t: 8, r: 12, b: 56, l: 48 },
                              paper_bgcolor: "rgba(0,0,0,0)",
                              plot_bgcolor: "#ffffff",
                              xaxis: { tickangle: bandingPreview.bands.length > 6 ? -30 : 0, tickfont: { size: 10 } },
                              yaxis: { title: { text: "Exposição", font: { size: 10 } }, gridcolor: "#f1f5f9" },
                            }}
                          />
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="py-10 text-center text-xs text-slate-400">
                      Selecione uma variável na tabela para inspecionar e configurar faixas de exibição.
                    </div>
                  )}
                </div>
              </div>
            ) : (
              /* Original Raw Rows Preview */
              <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
                <div className="overflow-x-auto">
                  <table className="min-w-full divide-y divide-slate-200 text-xs tabular-nums">
                    <thead className="bg-slate-50 text-slate-600">
                      <tr>
                        {columns.map((c) => (
                          <th key={c.name} className="whitespace-nowrap px-3 py-2 text-left font-semibold">
                            {c.name}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {detail.preview.map((row, idx) => (
                        <tr key={idx} className="hover:bg-slate-50">
                          {columns.map((c) => (
                            <td key={c.name} className="whitespace-nowrap px-3 py-1.5 text-slate-700">
                              {row[c.name] === null || row[c.name] === undefined
                                ? "null"
                                : String(row[c.name])}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </>
        )}
      </section>
    </div>
  );
}
