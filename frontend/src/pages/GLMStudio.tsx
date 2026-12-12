import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  FolderOpen,
  Play,
  Plus,
  Settings2,
  Trash2,
} from "lucide-react";
import { api } from "../api";
import { EmblemChart } from "../components/EmblemChart";
import { FactorTable } from "../components/FactorTable";
import type {
  ColumnLevelsResponse,
  DatasetDetail,
  DisplayBandingSpec,
  FamilyType,
  LinkType,
  ModelDetailResponse,
  ModelRecord,
  ModelSpec,
  OneWayDiagnosticResponse,
  TermSpec,
  TermType,
  ValidationIssue,
} from "../types";

interface GLMStudioProps {
  activeDatasetId: string | null;
  onGoToData: () => void;
}

export function GLMStudio({ activeDatasetId, onGoToData }: GLMStudioProps) {
  const [datasetDetail, setDatasetDetail] = useState<DatasetDetail | null>(null);
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [activeModelDetail, setActiveModelDetail] = useState<ModelDetailResponse | null>(null);

  // Builder state
  const [modelName, setModelName] = useState("Poisson Freq v1");
  const [family, setFamily] = useState<FamilyType>("poisson");
  const [link, setLink] = useState<LinkType>("auto");
  const [tweediePower, setTweediePower] = useState<number>(1.5);
  const [target, setTarget] = useState<string>("");
  const [exposure, setExposure] = useState<string>("");
  const [weight, setWeight] = useState<string>("");
  const [selectedTerms, setSelectedTerms] = useState<Record<string, TermSpec>>({});
  const [levelsCache, setLevelsCache] = useState<Record<string, ColumnLevelsResponse>>({});
  const [standardizeNumeric, setStandardizeNumeric] = useState(true);
  const [robustSe, setRobustSe] = useState(false);
  const [alpha, setAlpha] = useState<number>(0);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showBuilder, setShowBuilder] = useState(true);

  const [validationIssues, setValidationIssues] = useState<ValidationIssue[]>([]);
  const [fitting, setFitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Diagnostic chart state
  const [selectedVar, setSelectedVar] = useState<string | null>(null);
  const [diagnostic, setDiagnostic] = useState<OneWayDiagnosticResponse | null>(null);
  const [diagLoading, setDiagLoading] = useState(false);

  // Load dataset schema & saved models when dataset changes
  useEffect(() => {
    if (!activeDatasetId) {
      setDatasetDetail(null);
      setModels([]);
      setActiveModelDetail(null);
      setDiagnostic(null);
      return;
    }

    let cancelled = false;
    setError(null);
    setLevelsCache({});

    Promise.all([api.getDataset(activeDatasetId), api.listModels(activeDatasetId)])
      .then(([ds, savedModels]) => {
        if (cancelled) return;
        setDatasetDetail(ds);
        setModels(savedModels);

        const cols = ds.schema.columns;
        const defaultTarget =
          cols.find((c) => c.role === "target")?.name ??
          cols.find((c) => c.semantic_type === "integer" || c.semantic_type === "float")?.name ??
          cols[0]?.name ??
          "";
        const defaultExp = cols.find((c) => c.role === "exposure")?.name ?? "";
        const defaultW = cols.find((c) => c.role === "weight")?.name ?? "";

        setTarget(defaultTarget);
        setExposure(defaultExp);
        setWeight(defaultW);
        setModelName(`GLM ${savedModels.length + 1}`);

        // Pre-select all feature columns (except ignored)
        const initialTerms: Record<string, TermSpec> = {};
        for (const col of cols) {
          if (col.role === "feature") {
            const termType: TermType =
              col.semantic_type === "categorical"
                ? "categorical"
                : col.semantic_type === "ordinal"
                  ? "ordinal"
                  : "linear";
            initialTerms[col.name] = { column: col.name, term_type: termType, base_level: null };
          }
        }
        setSelectedTerms(initialTerms);

        if (savedModels.length > 0) {
          loadModel(savedModels[0].id);
        } else {
          setActiveModelDetail(null);
          setDiagnostic(null);
          setShowBuilder(true);
        }
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      });

    return () => {
      cancelled = true;
    };
  }, [activeDatasetId]);

  const loadModel = async (modelId: string) => {
    setError(null);
    try {
      const detail = await api.getModel(modelId);
      setActiveModelDetail(detail);
      const firstTerm = detail.model.spec.terms[0]?.column ?? null;
      const fallbackCol =
        firstTerm ??
        datasetDetail?.schema.columns.find((c) => c.role === "feature")?.name ??
        null;
      setSelectedVar(fallbackCol);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  // Load One-Way diagnostic whenever active model or selected variable changes
  useEffect(() => {
    if (!activeModelDetail || !selectedVar) {
      setDiagnostic(null);
      return;
    }
    let cancelled = false;
    setDiagLoading(true);
    api
      .oneWayDiagnostic(activeModelDetail.model.id, selectedVar)
      .then((res) => {
        if (!cancelled) setDiagnostic(res);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setDiagLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeModelDetail?.model.id, selectedVar]);

  const handleBandingChange = async (banding: DisplayBandingSpec) => {
    if (!activeModelDetail || !selectedVar) return;
    setDiagLoading(true);
    try {
      const res = await api.oneWayDiagnostic(activeModelDetail.model.id, selectedVar, banding);
      setDiagnostic(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDiagLoading(false);
    }
  };

  const candidateFeatures = useMemo(() => {
    if (!datasetDetail) return [];
    return datasetDetail.schema.columns.filter(
      (c) => c.role !== "ignored" && c.name !== target && c.name !== exposure && c.name !== weight
    );
  }, [datasetDetail, target, exposure, weight]);

  const buildSpec = (): ModelSpec | null => {
    if (!activeDatasetId || !target) return null;
    const terms = Object.values(selectedTerms).filter(
      (t) => t.column !== target && t.column !== exposure && t.column !== weight
    );
    return {
      dataset_id: activeDatasetId,
      name: modelName.trim() || `GLM ${models.length + 1}`,
      family,
      link,
      tweedie_power: tweediePower,
      target,
      exposure: exposure || null,
      weight: weight || null,
      terms,
      standardize_numeric: standardizeNumeric,
      alpha,
      l1_ratio: 0.0,
      robust_se: robustSe,
      parent_model_id: activeModelDetail?.model.id ?? null,
    };
  };

  const handleValidate = async () => {
    const spec = buildSpec();
    if (!spec) return;
    setError(null);
    try {
      const issues = await api.validateModel(spec);
      setValidationIssues(issues);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleFit = async () => {
    const spec = buildSpec();
    if (!spec) return;
    setFitting(true);
    setError(null);
    try {
      const issues = await api.validateModel(spec);
      setValidationIssues(issues);
      if (issues.some((i) => i.severity === "error")) {
        setFitting(false);
        return;
      }
      const res = await api.fitModel(spec);
      setActiveModelDetail(res);
      const updatedList = await api.listModels(activeDatasetId!);
      setModels(updatedList);
      setModelName(`GLM ${updatedList.length + 1}`);
      const firstTerm = res.model.spec.terms[0]?.column ?? candidateFeatures[0]?.name ?? null;
      setSelectedVar(firstTerm);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setFitting(false);
    }
  };

  const handleDeleteModel = async (id: string) => {
    try {
      await api.deleteModel(id);
      const updated = await api.listModels(activeDatasetId!);
      setModels(updated);
      if (activeModelDetail?.model.id === id) {
        if (updated.length > 0) {
          await loadModel(updated[0].id);
        } else {
          setActiveModelDetail(null);
          setDiagnostic(null);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const toggleTerm = (colName: string, semanticType: string) => {
    setSelectedTerms((prev) => {
      const next = { ...prev };
      if (next[colName]) {
        delete next[colName];
      } else {
        const termType: TermType =
          semanticType === "categorical"
            ? "categorical"
            : semanticType === "ordinal"
              ? "ordinal"
              : "linear";
        next[colName] = { column: colName, term_type: termType, base_level: null };
      }
      return next;
    });
  };

  const ensureLevelsLoaded = async (colName: string) => {
    if (!activeDatasetId || levelsCache[colName]) return;
    try {
      const res = await api.getColumnLevels(activeDatasetId, colName, exposure || null);
      setLevelsCache((prev) => ({ ...prev, [colName]: res }));
    } catch {
      // ignore
    }
  };

  const modeledColumnSet = useMemo(() => {
    return new Set(activeModelDetail?.model.spec.terms.map((t) => t.column) ?? []);
  }, [activeModelDetail]);

  const inspectableColumns = useMemo(() => {
    if (!datasetDetail || !activeModelDetail) return [];
    const m = activeModelDetail.model;
    return datasetDetail.schema.columns.filter(
      (c) =>
        c.role !== "ignored" &&
        c.name !== m.target &&
        c.name !== m.exposure &&
        c.name !== m.weight
    );
  }, [datasetDetail, activeModelDetail]);

  if (!activeDatasetId || !datasetDetail) {
    return (
      <div className="mx-auto max-w-2xl p-10">
        <div className="flex flex-col items-center rounded-xl border border-dashed border-slate-300 bg-white p-12 text-center">
          <BarChart3 className="h-10 w-10 text-slate-300" />
          <h2 className="mt-3 text-base font-semibold text-slate-900">
            Nenhum dataset selecionado
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Primeiro carregue ou importe um dataset no Data Studio (Radar) para configurar os tipos
            das variáveis e começar a modelagem no GLM Studio.
          </p>
          <button
            type="button"
            onClick={onGoToData}
            className="mt-4 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
          >
            Abrir Data Studio
          </button>
        </div>
      </div>
    );
  }

  const metrics = activeModelDetail?.model.metrics;

  return (
    <div className="mx-auto grid max-w-[1600px] grid-cols-1 gap-5 p-5 lg:grid-cols-12">
      {/* Left Rail: Saved Models + Model Builder */}
      <aside className="space-y-4 lg:col-span-4 xl:col-span-3">
        {/* Saved Models List */}
        <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
          <div className="mb-2.5 flex items-center justify-between">
            <div className="flex items-center gap-1.5">
              <FolderOpen className="h-4 w-4 text-indigo-600" />
              <h2 className="text-xs font-bold uppercase tracking-wide text-slate-700">
                Modelos Salvos ({models.length})
              </h2>
            </div>
            <button
              type="button"
              onClick={() => setShowBuilder((v) => !v)}
              className="inline-flex items-center gap-1 rounded-md bg-indigo-50 px-2 py-1 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100"
            >
              <Plus className="h-3.5 w-3.5" />
              {showBuilder ? "Ocultar Builder" : "Novo GLM"}
            </button>
          </div>

          <div className="max-h-48 space-y-1.5 overflow-y-auto">
            {models.length === 0 ? (
              <p className="rounded-lg border border-dashed border-slate-200 p-3 text-center text-xs text-slate-400">
                Nenhum GLM treinado neste dataset ainda.
              </p>
            ) : (
              models.map((m) => {
                const isActive = m.id === activeModelDetail?.model.id;
                return (
                  <div
                    key={m.id}
                    className={`group flex items-center justify-between rounded-lg border px-2.5 py-2 transition ${
                      isActive
                        ? "border-indigo-300 bg-indigo-50/70"
                        : "border-transparent hover:border-slate-200 hover:bg-slate-50"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => loadModel(m.id)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="truncate text-xs font-semibold text-slate-900">{m.name}</div>
                      <div className="mt-0.5 flex items-center gap-2 text-[11px] tabular-nums text-slate-500">
                        <span className="uppercase">{m.family}</span>
                        <span>·</span>
                        <span>Dev {m.metrics.deviance_explained_pct.toFixed(1)}%</span>
                        <span>·</span>
                        <span>{m.fit_time_ms.toFixed(0)}ms</span>
                      </div>
                    </button>
                    <button
                      type="button"
                      title="Excluir modelo"
                      onClick={() => handleDeleteModel(m.id)}
                      className="ml-1 rounded p-1 text-slate-400 opacity-0 hover:bg-red-50 hover:text-red-600 group-hover:opacity-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Model Builder Panel */}
        {showBuilder && (
          <div className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
            <div className="flex items-center justify-between border-b border-slate-100 pb-2">
              <h3 className="text-sm font-bold text-slate-900">Construtor de GLM</h3>
              <span className="rounded bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-600">
                glum + Polars
              </span>
            </div>

            <div>
              <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                Nome do Modelo
              </label>
              <input
                type="text"
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-[11px] font-semibold text-slate-600">Família</label>
                <select
                  value={family}
                  onChange={(e) => setFamily(e.target.value as FamilyType)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                >
                  <option value="poisson">Poisson (Frequência)</option>
                  <option value="gamma">Gamma (Severidade)</option>
                  <option value="tweedie">Tweedie (Prêmio Puro)</option>
                  <option value="binomial">Binomial (Logístico)</option>
                  <option value="gaussian">Gaussian (Normal)</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-semibold text-slate-600">Link</label>
                <select
                  value={link}
                  onChange={(e) => setLink(e.target.value as LinkType)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                >
                  <option value="auto">Auto (Canônico/Log)</option>
                  <option value="log">Log</option>
                  <option value="identity">Identity</option>
                  <option value="logit">Logit</option>
                </select>
              </div>
            </div>

            {family === "tweedie" && (
              <div>
                <label className="mb-1 flex justify-between text-[11px] font-semibold text-slate-600">
                  <span>Potência Tweedie (p)</span>
                  <span className="tabular-nums text-indigo-700">{tweediePower.toFixed(2)}</span>
                </label>
                <input
                  type="range"
                  min={1.05}
                  max={1.95}
                  step={0.05}
                  value={tweediePower}
                  onChange={(e) => setTweediePower(Number(e.target.value))}
                  className="w-full accent-indigo-600"
                />
              </div>
            )}

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-[11px] font-semibold text-slate-600">Target (Y)</label>
                <select
                  value={target}
                  onChange={(e) => setTarget(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                >
                  {datasetDetail.schema.columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                  Exposição (Offset)
                </label>
                <select
                  value={exposure}
                  onChange={(e) => setExposure(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                >
                  <option value="">(Nenhuma)</option>
                  {datasetDetail.schema.columns
                    .filter((c) => c.name !== target)
                    .map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                      </option>
                    ))}
                </select>
              </div>
            </div>

            {/* Predictors list */}
            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[11px] font-semibold text-slate-600">
                  Variáveis Explicativas ({Object.keys(selectedTerms).length})
                </span>
                <button
                  type="button"
                  onClick={handleValidate}
                  className="text-[11px] font-medium text-indigo-600 hover:underline"
                >
                  Validar dados
                </button>
              </div>
              <div className="max-h-60 space-y-1.5 overflow-y-auto rounded-lg border border-slate-200 bg-slate-50/70 p-2">
                {candidateFeatures.map((col) => {
                  const activeTerm = selectedTerms[col.name];
                  const isCat =
                    activeTerm &&
                    (activeTerm.term_type === "categorical" || activeTerm.term_type === "ordinal");
                  const lvlData = levelsCache[col.name];
                  return (
                    <div
                      key={col.name}
                      className="rounded-md bg-white px-2 py-1.5 text-xs ring-1 ring-slate-200/80"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2">
                          <input
                            type="checkbox"
                            checked={Boolean(activeTerm)}
                            onChange={() => toggleTerm(col.name, col.semantic_type)}
                            className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                          />
                          <span className="truncate font-medium text-slate-800">{col.name}</span>
                        </label>
                        {activeTerm ? (
                          <select
                            value={activeTerm.term_type}
                            onChange={(e) =>
                              setSelectedTerms((prev) => ({
                                ...prev,
                                [col.name]: {
                                  ...prev[col.name],
                                  term_type: e.target.value as TermType,
                                },
                              }))
                            }
                            className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[11px] text-slate-700"
                          >
                            <option value="categorical">Categ.</option>
                            <option value="ordinal">Ordinal</option>
                            <option value="linear">Linear</option>
                          </select>
                        ) : (
                          <span className="text-[10px] text-slate-400">{col.semantic_type}</span>
                        )}
                      </div>

                      {isCat && (
                        <div className="mt-1.5 flex items-center justify-between gap-2 pl-5">
                          <span className="text-[10px] text-slate-500">Nível base:</span>
                          <select
                            value={activeTerm.base_level ?? ""}
                            onFocus={() => ensureLevelsLoaded(col.name)}
                            onChange={(e) =>
                              setSelectedTerms((prev) => ({
                                ...prev,
                                [col.name]: {
                                  ...prev[col.name],
                                  base_level: e.target.value || null,
                                },
                              }))
                            }
                            className="max-w-[140px] rounded border border-slate-200 bg-white px-1.5 py-0.5 text-[10px] text-slate-700"
                          >
                            <option value="">Auto (maior exposição)</option>
                            {(lvlData?.levels ?? []).map((l) => (
                              <option key={l.level} value={l.level}>
                                {l.level} ({l.exposure_pct.toFixed(0)}%)
                              </option>
                            ))}
                          </select>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Advanced toggles */}
            <div>
              <button
                type="button"
                onClick={() => setShowAdvanced((v) => !v)}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-600 hover:text-slate-900"
              >
                <Settings2 className="h-3.5 w-3.5" />
                Opções avançadas de ajuste
              </button>
              {showAdvanced && (
                <div className="mt-2 space-y-2 rounded-lg bg-slate-50 p-2.5 text-xs">
                  <label className="flex cursor-pointer items-center gap-2 text-slate-700">
                    <input
                      type="checkbox"
                      checked={standardizeNumeric}
                      onChange={(e) => setStandardizeNumeric(e.target.checked)}
                      className="rounded border-slate-300 text-indigo-600"
                    />
                    Padronizar contínuas internamente (exibe na escala original)
                  </label>
                  <label className="flex cursor-pointer items-center gap-2 text-slate-700">
                    <input
                      type="checkbox"
                      checked={robustSe}
                      onChange={(e) => setRobustSe(e.target.checked)}
                      className="rounded border-slate-300 text-indigo-600"
                    />
                    Erros padrão robustos (Sandwich / HC)
                  </label>
                  <div>
                    <label className="mb-0.5 block text-[11px] text-slate-600">
                      Peso opcional (sample_weight)
                    </label>
                    <select
                      value={weight}
                      onChange={(e) => setWeight(e.target.value)}
                      className="w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                    >
                      <option value="">(Nenhum)</option>
                      {datasetDetail.schema.columns
                        .filter((c) => c.name !== target && c.name !== exposure)
                        .map((c) => (
                          <option key={c.name} value={c.name}>
                            {c.name}
                          </option>
                        ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-0.5 block text-[11px] text-slate-600">
                      Regularização L2 (alpha, 0 = GLM clássico)
                    </label>
                    <input
                      type="number"
                      min={0}
                      step={0.001}
                      value={alpha}
                      onChange={(e) => setAlpha(Math.max(0, Number(e.target.value)))}
                      className="w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs tabular-nums"
                    />
                  </div>
                </div>
              )}
            </div>

            {/* Validation Issues */}
            {validationIssues.length > 0 && (
              <div className="space-y-1.5">
                {validationIssues.map((iss, idx) => (
                  <div
                    key={idx}
                    className={`flex items-start gap-2 rounded-lg px-2.5 py-2 text-[11px] ${
                      iss.severity === "error"
                        ? "bg-red-50 text-red-700 ring-1 ring-red-200"
                        : "bg-amber-50 text-amber-800 ring-1 ring-amber-200"
                    }`}
                  >
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                    <span>{iss.message}</span>
                  </div>
                ))}
              </div>
            )}

            <button
              type="button"
              disabled={fitting}
              onClick={handleFit}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-3 py-2.5 text-xs font-semibold text-white shadow-xs transition hover:bg-indigo-700 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {fitting ? "Ajustando GLM (glum)..." : "Treinar e Salvar GLM"}
            </button>
          </div>
        )}
      </aside>

      {/* Main Right Workspace: Emblem Diagnostics */}
      <section className="space-y-4 lg:col-span-8 xl:col-span-9">
        {error && (
          <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs font-medium text-red-700">
            {error}
          </div>
        )}

        {!activeModelDetail ? (
          <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white py-24 text-center">
            <BarChart3 className="h-11 w-11 text-slate-300" />
            <h3 className="mt-3 text-base font-semibold text-slate-800">
              GLM Studio (estilo WTW Emblem)
            </h3>
            <p className="mt-1 max-w-md text-xs text-slate-500">
              Configure a família (Poisson, Gamma, Tweedie, Binomial ou Gaussian), escolha as
              variáveis à esquerda e clique em <strong>Treinar e Salvar GLM</strong> para inspecionar
              gráficos One-Way (Observado, Estimado, Efeito ± 2 SE e Exposição) e a Beta Page.
            </p>
          </div>
        ) : (
          <>
            {/* Active Model Header + KPI Strip */}
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="text-base font-bold text-slate-900">
                      {activeModelDetail.model.name}
                    </h2>
                    <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs font-semibold uppercase text-indigo-700">
                      {activeModelDetail.model.family} · {activeModelDetail.model.link}
                    </span>
                    {metrics?.converged && (
                      <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-700">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Convergiu ({metrics.n_iter} iter · {activeModelDetail.model.fit_time_ms.toFixed(0)}ms)
                      </span>
                    )}
                  </div>
                  <p className="mt-0.5 text-xs text-slate-500">
                    Target: <strong>{activeModelDetail.model.target}</strong>
                    {activeModelDetail.model.exposure && (
                      <>
                        {" · "}Exposição: <strong>{activeModelDetail.model.exposure}</strong>
                      </>
                    )}
                    {" · "}Parâmetros: <strong>{metrics?.n_params}</strong>
                  </p>
                </div>
              </div>

              {metrics && (
                <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6 tabular-nums">
                  <div className="rounded-lg bg-slate-50 p-2.5">
                    <div className="text-[11px] text-slate-500">% Dev. Explicada</div>
                    <div className="text-base font-bold text-indigo-700">
                      {metrics.deviance_explained_pct.toFixed(2)}%
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2.5">
                    <div className="text-[11px] text-slate-500">Deviance</div>
                    <div className="text-base font-bold text-slate-900">
                      {metrics.deviance.toLocaleString("pt-BR", { maximumFractionDigits: 1 })}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2.5">
                    <div className="text-[11px] text-slate-500">AIC</div>
                    <div className="text-base font-bold text-slate-900">
                      {metrics.aic !== null
                        ? metrics.aic.toLocaleString("pt-BR", { maximumFractionDigits: 1 })
                        : "—"}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2.5">
                    <div className="text-[11px] text-slate-500">BIC</div>
                    <div className="text-base font-bold text-slate-900">
                      {metrics.bic !== null
                        ? metrics.bic.toLocaleString("pt-BR", { maximumFractionDigits: 1 })
                        : "—"}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2.5">
                    <div className="text-[11px] text-slate-500">A / E Global</div>
                    <div className="text-base font-bold text-emerald-700">
                      {metrics.actual_to_expected.toFixed(4)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2.5">
                    <div className="text-[11px] text-slate-500">Dispersão</div>
                    <div className="text-base font-bold text-slate-900">
                      {metrics.dispersion !== null ? metrics.dispersion.toFixed(3) : "—"}
                    </div>
                  </div>
                </div>
              )}

              {activeModelDetail.model.warnings.length > 0 && (
                <div className="mt-3 flex flex-wrap gap-2">
                  {activeModelDetail.model.warnings.map((w, i) => (
                    <div
                      key={i}
                      className="inline-flex items-center gap-1.5 rounded-md bg-amber-50 px-2.5 py-1 text-[11px] text-amber-800 ring-1 ring-amber-200"
                    >
                      <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                      {w.message}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Variable Selector Pills (Modeled vs Candidate/Unmodeled) */}
            <div className="rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-xs">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-700">
                  Inspecionar Variável no Gráfico One-Way
                </span>
                <span className="text-[11px] text-slate-400">
                  Verde = no modelo · Cinza = candidata (verifica sinal residual)
                </span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {inspectableColumns.map((col) => {
                  const inModel = modeledColumnSet.has(col.name);
                  const active = selectedVar === col.name;
                  return (
                    <button
                      key={col.name}
                      type="button"
                      onClick={() => setSelectedVar(col.name)}
                      className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                        active
                          ? "bg-slate-900 text-white shadow-xs"
                          : inModel
                            ? "bg-emerald-50 text-emerald-800 ring-1 ring-emerald-200 hover:bg-emerald-100"
                            : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                      }`}
                    >
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          active ? "bg-emerald-400" : inModel ? "bg-emerald-500" : "bg-slate-400"
                        }`}
                      />
                      {col.name}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Emblem One-Way Diagnostic Chart */}
            {diagnostic && (
              <EmblemChart
                diagnostic={diagnostic}
                loading={diagLoading}
                onBandingChange={handleBandingChange}
              />
            )}

            {/* Factor Table + Full Beta Page */}
            <FactorTable
              diagnostic={diagnostic}
              allParameters={activeModelDetail.parameter_table}
            />
          </>
        )}
      </section>
    </div>
  );
}
