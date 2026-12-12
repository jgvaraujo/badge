import { useCallback, useEffect, useMemo, useState } from "react";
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
import { BetasPanel } from "../components/FactorTable";
import { OneWayChart } from "../components/OneWayChart";
import { VariableSelector, type VariableOption } from "../components/VariableSelector";
import type {
  AppSettings,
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
  TransformKind,
  TransformSpec,
  ValidationIssue,
} from "../types";

interface GLMStudioProps {
  activeDatasetId: string | null;
  onGoToData: () => void;
  settings: AppSettings;
}

const DEFAULT_SETTINGS_FALLBACK: AppSettings = {
  significance_criterion: "pvalue",
  p_insignificant: 0.1,
  p_borderline: 0.05,
  se_pct_high: 50,
  se_pct_medium: 25,
  default_family: "poisson",
  default_link: "auto",
  default_standardize_numeric: true,
  default_robust_se: false,
  default_alpha: 0,
  default_banding_strategy: "exposure_quantile",
  default_n_bins: 10,
  confidence_level: 0.95,
  show_one_way_table: true,
  show_beta_table: true,
  sample_n_rows: 15000,
};

function defaultTransform(): TransformSpec {
  return { kind: "none", degree: 2, expression: null };
}

export function GLMStudio({ activeDatasetId, onGoToData, settings }: GLMStudioProps) {
  const cfg = settings ?? DEFAULT_SETTINGS_FALLBACK;
  const [datasetDetail, setDatasetDetail] = useState<DatasetDetail | null>(null);
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [activeModelDetail, setActiveModelDetail] = useState<ModelDetailResponse | null>(null);

  const [modelName, setModelName] = useState("Poisson Freq v1");
  const [family, setFamily] = useState<FamilyType>(cfg.default_family);
  const [link, setLink] = useState<LinkType>(cfg.default_link);
  const [tweediePower, setTweediePower] = useState(1.5);
  const [target, setTarget] = useState("");
  const [exposure, setExposure] = useState("");
  const [weight, setWeight] = useState("");
  const [selectedTerms, setSelectedTerms] = useState<Record<string, TermSpec>>({});
  const [levelsCache, setLevelsCache] = useState<Record<string, ColumnLevelsResponse>>({});
  const [standardizeNumeric, setStandardizeNumeric] = useState(cfg.default_standardize_numeric);
  const [robustSe, setRobustSe] = useState(cfg.default_robust_se);
  const [alpha, setAlpha] = useState(cfg.default_alpha);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showBuilder, setShowBuilder] = useState(true);

  const [validationIssues, setValidationIssues] = useState<ValidationIssue[]>([]);
  const [validationBanner, setValidationBanner] = useState<string | null>(null);
  const [validationBannerTone, setValidationBannerTone] = useState<"ok" | "warn" | "error" | null>(
    null
  );
  const [fitting, setFitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [selectedVar, setSelectedVar] = useState<string | null>(null);
  const [diagnostic, setDiagnostic] = useState<OneWayDiagnosticResponse | null>(null);
  const [diagLoading, setDiagLoading] = useState(false);

  const canBeLinearMap = useMemo(() => {
    const map: Record<string, boolean> = {};
    for (const c of datasetDetail?.schema.columns ?? []) {
      map[c.name] = Boolean(c.can_be_linear);
    }
    // Prefer profile if available (always up to date)
    for (const p of datasetDetail?.profiles ?? []) {
      map[p.name] = Boolean(p.can_be_linear);
    }
    return map;
  }, [datasetDetail]);

  const pickPreservedVar = useCallback(
    (
      preferred: string | null,
      detail: ModelDetailResponse,
      ds: DatasetDetail | null
    ): string | null => {
      const m = detail.model;
      const blocked = new Set([m.target, m.exposure, m.weight].filter(Boolean) as string[]);
      const available = (ds?.schema.columns ?? [])
        .filter((c) => c.role !== "ignored" && !blocked.has(c.name))
        .map((c) => c.name);
      if (preferred && available.includes(preferred)) return preferred;
      return m.spec.terms[0]?.column ?? available[0] ?? null;
    },
    []
  );

  const loadModel = useCallback(
    async (modelId: string, preserveVar?: string | null) => {
      setError(null);
      try {
        const detail = await api.getModel(modelId);
        setActiveModelDetail(detail);
        setSelectedVar((prev) =>
          pickPreservedVar(preserveVar !== undefined ? preserveVar : prev, detail, datasetDetail)
        );
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [datasetDetail, pickPreservedVar]
  );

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
    setValidationBanner(null);
    setValidationBannerTone(null);
    setValidationIssues([]);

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
        setFamily(cfg.default_family);
        setLink(cfg.default_link);
        setStandardizeNumeric(cfg.default_standardize_numeric);
        setRobustSe(cfg.default_robust_se);
        setAlpha(cfg.default_alpha);
        const initialTerms: Record<string, TermSpec> = {};
        for (const col of cols) {
          if (col.role === "feature") {
            const canLinear = Boolean(col.can_be_linear);
            const termType: TermType =
              col.semantic_type === "categorical"
                ? "categorical"
                : col.semantic_type === "ordinal"
                  ? "ordinal"
                  : canLinear
                    ? "linear"
                    : "categorical";
            initialTerms[col.name] = {
              column: col.name,
              term_type: termType,
              base_level: null,
              transform: defaultTransform(),
            };
          }
        }
        setSelectedTerms(initialTerms);

        if (savedModels.length > 0) {
          api.getModel(savedModels[0].id).then((detail) => {
            if (cancelled) return;
            setActiveModelDetail(detail);
            setSelectedVar((prev) => pickPreservedVar(prev, detail, ds));
          });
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
  }, [activeDatasetId]); // eslint-disable-line react-hooks/exhaustive-deps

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

  const clearValidationFeedback = () => {
    setValidationBanner(null);
    setValidationBannerTone(null);
  };

  const buildSpec = (): ModelSpec | null => {
    if (!activeDatasetId || !target) return null;
    const terms = Object.values(selectedTerms)
      .filter((t) => t.column !== target && t.column !== exposure && t.column !== weight)
      .map((t) => ({
        ...t,
        transform:
          t.term_type === "linear" && t.transform && t.transform.kind !== "none"
            ? t.transform
            : null,
      }));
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
      const nErr = issues.filter((i) => i.severity === "error").length;
      const nWarn = issues.filter((i) => i.severity === "warning").length;
      if (nErr === 0 && nWarn === 0) {
        setValidationBannerTone("ok");
        setValidationBanner(
          "Validação concluída: nenhum erro ou alerta. O modelo está pronto para treinar."
        );
      } else if (nErr > 0) {
        setValidationBannerTone("error");
        setValidationBanner(
          `Validação encontrou ${nErr} erro(s) bloqueante(s)${nWarn ? ` e ${nWarn} alerta(s)` : ""}. Corrija antes de treinar.`
        );
      } else {
        setValidationBannerTone("warn");
        setValidationBanner(
          `Validação OK para treino, com ${nWarn} alerta(s) (níveis finos, nulos, etc.). Revise abaixo.`
        );
      }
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
        setValidationBannerTone("error");
        setValidationBanner("Treino bloqueado: há erros de validação. Corrija os itens abaixo.");
        setFitting(false);
        return;
      }
      const preserved = selectedVar;
      const res = await api.fitModel(spec);
      setActiveModelDetail(res);
      const updatedList = await api.listModels(activeDatasetId!);
      setModels(updatedList);
      setModelName(`GLM ${updatedList.length + 1}`);
      setSelectedVar(pickPreservedVar(preserved, res, datasetDetail));
      setValidationBannerTone("ok");
      setValidationBanner("Modelo treinado e salvo com sucesso.");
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
          await loadModel(updated[0].id, selectedVar);
        } else {
          setActiveModelDetail(null);
          setDiagnostic(null);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const toggleTerm = (colName: string, semanticType: string, canLinear: boolean) => {
    clearValidationFeedback();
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
              : canLinear
                ? "linear"
                : "categorical";
        next[colName] = {
          column: colName,
          term_type: termType,
          base_level: null,
          transform: defaultTransform(),
        };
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

  const modeledColumnSet = useMemo(
    () => new Set(activeModelDetail?.model.spec.terms.map((t) => t.column) ?? []),
    [activeModelDetail]
  );

  const variableOptions: VariableOption[] = useMemo(() => {
    if (!datasetDetail || !activeModelDetail) return [];
    const m = activeModelDetail.model;
    const blocked = new Set([m.target, m.exposure, m.weight].filter(Boolean) as string[]);
    const paramByTerm = new Map<string, { p: number | null; se_pct: number | null }[]>();
    for (const row of activeModelDetail.parameter_table) {
      if (row.term_type === "intercept" || row.is_base) continue;
      const list = paramByTerm.get(row.term) ?? [];
      list.push({ p: row.p_value, se_pct: row.se_pct });
      paramByTerm.set(row.term, list);
    }

    return datasetDetail.schema.columns
      .filter((c) => c.role !== "ignored" && !blocked.has(c.name))
      .map((c) => {
        const inModel = modeledColumnSet.has(c.name);
        let significance: VariableOption["significance"] = null;
        if (inModel) {
          const rows = paramByTerm.get(c.name) ?? [];
          const worst = rows.reduce<"ok" | "borderline" | "insignificant" | null>((acc, r) => {
            let s: "ok" | "borderline" | "insignificant" = "ok";
            if (cfg.significance_criterion !== "se_pct" && r.p !== null) {
              if (r.p >= cfg.p_insignificant) s = "insignificant";
              else if (r.p >= cfg.p_borderline) s = "borderline";
            }
            if (cfg.significance_criterion !== "pvalue" && r.se_pct !== null) {
              if (r.se_pct > cfg.se_pct_high) s = "insignificant";
              else if (r.se_pct > cfg.se_pct_medium && s === "ok") s = "borderline";
            }
            if (acc === "insignificant" || s === "insignificant") return "insignificant";
            if (acc === "borderline" || s === "borderline") return "borderline";
            return "ok";
          }, null);
          significance = worst;
        }
        return { name: c.name, inModel, significance };
      });
  }, [datasetDetail, activeModelDetail, modeledColumnSet, cfg]);

  if (!activeDatasetId || !datasetDetail) {
    return (
      <div className="mx-auto max-w-2xl p-10">
        <div className="flex flex-col items-center rounded-xl border border-dashed border-slate-300 bg-white p-12 text-center">
          <BarChart3 className="h-10 w-10 text-slate-300" />
          <h2 className="mt-3 text-base font-semibold text-slate-900">Nenhum dataset selecionado</h2>
          <p className="mt-1 text-xs text-slate-500">
            Primeiro carregue ou importe um dataset no Data Studio para tipar as variáveis e começar a
            modelagem no GLM Studio.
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
      <aside className="space-y-4 lg:col-span-4 xl:col-span-3">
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
                      onClick={() => loadModel(m.id, selectedVar)}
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
                onChange={(e) => {
                  setModelName(e.target.value);
                  clearValidationFeedback();
                }}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-[11px] font-semibold text-slate-600">Família</label>
                <select
                  value={family}
                  onChange={(e) => {
                    setFamily(e.target.value as FamilyType);
                    clearValidationFeedback();
                  }}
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
                  onChange={(e) => {
                    setLink(e.target.value as LinkType);
                    clearValidationFeedback();
                  }}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                >
                  <option value="auto">Auto</option>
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
                  onChange={(e) => {
                    setTarget(e.target.value);
                    clearValidationFeedback();
                  }}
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
                  onChange={(e) => {
                    setExposure(e.target.value);
                    clearValidationFeedback();
                  }}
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

            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[11px] font-semibold text-slate-600">
                  Variáveis Explicativas ({Object.keys(selectedTerms).length})
                </span>
                <button
                  type="button"
                  onClick={handleValidate}
                  title="Verifica se target, exposição e preditores estão prontos para o ajuste (domínio, nulos, linearidade, transformações)."
                  className="text-[11px] font-medium text-indigo-600 hover:underline"
                >
                  Validar dados
                </button>
              </div>

              {validationBanner && (
                <div
                  className={`mb-2 rounded-lg px-2.5 py-2 text-[11px] ${
                    validationBannerTone === "ok"
                      ? "bg-emerald-50 text-emerald-800 ring-1 ring-emerald-200"
                      : validationBannerTone === "error"
                        ? "bg-red-50 text-red-700 ring-1 ring-red-200"
                        : "bg-amber-50 text-amber-800 ring-1 ring-amber-200"
                  }`}
                >
                  {validationBanner}
                </div>
              )}

              <div className="max-h-72 space-y-1.5 overflow-y-auto rounded-lg border border-slate-200 bg-slate-50/70 p-2">
                {candidateFeatures.map((col) => {
                  const activeTerm = selectedTerms[col.name];
                  const canLinear = Boolean(canBeLinearMap[col.name]);
                  const isCat =
                    activeTerm &&
                    (activeTerm.term_type === "categorical" || activeTerm.term_type === "ordinal");
                  const isLinear = activeTerm?.term_type === "linear";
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
                            onChange={() =>
                              toggleTerm(col.name, col.semantic_type, canLinear)
                            }
                            className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                          />
                          <span className="truncate font-medium text-slate-800">{col.name}</span>
                        </label>
                        {activeTerm ? (
                          <select
                            value={activeTerm.term_type}
                            onChange={(e) => {
                              clearValidationFeedback();
                              const nextType = e.target.value as TermType;
                              if (nextType === "linear" && !canLinear) return;
                              setSelectedTerms((prev) => ({
                                ...prev,
                                [col.name]: {
                                  ...prev[col.name],
                                  term_type: nextType,
                                  transform:
                                    nextType === "linear"
                                      ? prev[col.name].transform ?? defaultTransform()
                                      : defaultTransform(),
                                },
                              }));
                            }}
                            className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[11px] text-slate-700"
                          >
                            <option value="categorical">Categ.</option>
                            <option value="ordinal">Ordinal</option>
                            {canLinear && <option value="linear">Linear</option>}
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

                      {isLinear && (
                        <div className="mt-1.5 space-y-1 pl-5">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-[10px] text-slate-500">Transformação:</span>
                            <select
                              value={activeTerm.transform?.kind ?? "none"}
                              onChange={(e) => {
                                clearValidationFeedback();
                                const kind = e.target.value as TransformKind;
                                setSelectedTerms((prev) => ({
                                  ...prev,
                                  [col.name]: {
                                    ...prev[col.name],
                                    transform: {
                                      kind,
                                      degree: kind === "poly" ? prev[col.name].transform?.degree ?? 2 : 2,
                                      expression:
                                        kind === "manual"
                                          ? prev[col.name].transform?.expression ?? "log(x)"
                                          : null,
                                    },
                                  },
                                }));
                              }}
                              className="max-w-[150px] rounded border border-slate-200 bg-white px-1.5 py-0.5 text-[10px] text-slate-700"
                            >
                              <option value="none">Nenhuma</option>
                              <option value="log">log(x)</option>
                              <option value="log1p">log1p(x)</option>
                              <option value="sqrt">sqrt(x)</option>
                              <option value="poly">Polinômio</option>
                              <option value="manual">Manual</option>
                            </select>
                          </div>
                          {activeTerm.transform?.kind === "poly" && (
                            <select
                              value={activeTerm.transform.degree ?? 2}
                              onChange={(e) =>
                                setSelectedTerms((prev) => ({
                                  ...prev,
                                  [col.name]: {
                                    ...prev[col.name],
                                    transform: {
                                      ...(prev[col.name].transform ?? defaultTransform()),
                                      kind: "poly",
                                      degree: Number(e.target.value),
                                    },
                                  },
                                }))
                              }
                              className="w-full rounded border border-slate-200 bg-white px-1.5 py-0.5 text-[10px]"
                            >
                              <option value={2}>Grau 2</option>
                              <option value={3}>Grau 3</option>
                            </select>
                          )}
                          {activeTerm.transform?.kind === "manual" && (
                            <input
                              type="text"
                              value={activeTerm.transform.expression ?? ""}
                              onChange={(e) =>
                                setSelectedTerms((prev) => ({
                                  ...prev,
                                  [col.name]: {
                                    ...prev[col.name],
                                    transform: {
                                      kind: "manual",
                                      degree: 2,
                                      expression: e.target.value,
                                    },
                                  },
                                }))
                              }
                              placeholder="ex: log(x+1) ou x**2"
                              className="w-full rounded border border-slate-200 bg-white px-1.5 py-0.5 text-[10px] font-mono"
                            />
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>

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
                      Regularização L2 (alpha)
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

      <section className="space-y-4 lg:col-span-8 xl:col-span-9">
        {error && (
          <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs font-medium text-red-700">
            {error}
          </div>
        )}

        {!activeModelDetail ? (
          <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white py-24 text-center">
            <BarChart3 className="h-11 w-11 text-slate-300" />
            <h3 className="mt-3 text-base font-semibold text-slate-800">GLM Studio</h3>
            <p className="mt-1 max-w-md text-xs text-slate-500">
              Configure a família, escolha as variáveis à esquerda e clique em{" "}
              <strong>Treinar e Salvar GLM</strong> para inspecionar gráficos One-Way e a tabela de
              Betas.
            </p>
          </div>
        ) : (
          <>
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-3">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-base font-bold text-slate-900">
                      {activeModelDetail.model.name}
                    </h2>
                    <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs font-semibold uppercase text-indigo-700">
                      {activeModelDetail.model.family} · {activeModelDetail.model.link}
                    </span>
                    {metrics?.converged && (
                      <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-700">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Convergiu ({metrics.n_iter} iter ·{" "}
                        {activeModelDetail.model.fit_time_ms.toFixed(0)}ms)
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
                <BetasPanel
                  allParameters={activeModelDetail.parameter_table}
                  settings={cfg}
                />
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

            <div className="space-y-2">
              <VariableSelector
                variables={variableOptions}
                selected={selectedVar}
                onSelect={setSelectedVar}
              />

              {diagnostic ? (
                <OneWayChart
                  diagnostic={diagnostic}
                  loading={diagLoading}
                  onBandingChange={handleBandingChange}
                  confidenceLevel={cfg.confidence_level}
                  showTableInitially={cfg.show_one_way_table}
                />
              ) : selectedVar ? (
                <div className="rounded-xl border border-dashed border-slate-200 bg-white px-4 py-8 text-center text-xs text-slate-400">
                  {diagLoading ? "Carregando One-Way…" : "Sem diagnóstico para esta variável."}
                </div>
              ) : (
                <div className="rounded-xl border border-dashed border-slate-200 bg-white px-4 py-8 text-center text-xs text-slate-400">
                  Selecione uma variável para o diagnóstico One-Way.
                </div>
              )}
            </div>
          </>
        )}
      </section>
    </div>
  );
}
