import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  BarChart3,
  Bug,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronsDown,
  ChevronsUp,
  ChevronRight,
  ChevronUp,
  FolderOpen,
  GripVertical,
  BadgeCheck,
  FilePenLine,
  PanelLeftClose,
  Pencil,
  Play,
  Plus,
  Save,
  Settings,
  Trash2,
} from "lucide-react";
import { api } from "../api";
import { BetasPanel } from "../components/FactorTable";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { ModelStructureDialog } from "../components/ModelStructureDialog";
import { useNotifications } from "../components/NotificationCenter";
import { OneWayChart } from "../components/OneWayChart";
import { SaveModelDialog } from "../components/SaveModelDialog";
import { TermVariantDialog } from "../components/TermVariantDialog";
import { VariableSelector, type VariableOption } from "../components/VariableSelector";
import { VariableSettingsDialog } from "../components/VariableSettingsDialog";
import { VariableTermGroup } from "../components/VariableTermGroup";
import {
  flattenColumnSettings,
  flattenIncludedTerms,
  hydrateConfigsFromSpec,
  isNumericContext,
  makeBasicVariant,
  makeVariableConfig,
  mergeOrder,
  moveItemInList,
  newVariantId,
  rootChecked,
  termTypeFromSemantic,
} from "../modelingDefaults";
import type {
  AppSettings,
  ColumnLevelsResponse,
  ColumnModelingSettings,
  DatasetDetail,
  DisplayBandingSpec,
  FamilyType,
  LinkType,
  DraftBuilderState,
  ModelDetailResponse,
  ModelRecord,
  ModelSpec,
  OneWayDiagnosticResponse,
  TermVariant,
  TransformSpec,
  ValidationIssue,
  VariableModelingConfig,
} from "../types";

interface GLMStudioProps {
  activeDatasetId: string | null;
  onGoToData: () => void;
  settings: AppSettings;
  /** Bumps when Data Studio persists schema so term defaults refresh. */
  schemaEpoch?: number;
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
  notification_toast_seconds: 5,
};

function isDefaultDraftName(name: string): boolean {
  const trimmed = name.trim();
  return !trimmed || trimmed === "Rascunho";
}

function nextModeloName(models: ModelRecord[]): string {
  let maxN = 0;
  const pattern = /^Modelo\s+(\d+)$/i;
  for (const model of models) {
    if (model.id.startsWith("draft__")) continue;
    const match = model.name.trim().match(pattern);
    if (!match) continue;
    const n = Number(match[1]);
    if (Number.isFinite(n)) maxN = Math.max(maxN, n);
  }
  return `Modelo ${maxN + 1}`;
}

function resolveSavedModelName(name: string, models: ModelRecord[]): string {
  return isDefaultDraftName(name) ? nextModeloName(models) : name.trim();
}

function oneWayBandingKey(datasetId: string): string {
  return `badge:oneWayBanding:${datasetId}`;
}

function loadOneWayBanding(datasetId: string): Record<string, DisplayBandingSpec> {
  try {
    const raw = localStorage.getItem(oneWayBandingKey(datasetId));
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, DisplayBandingSpec>;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function persistOneWayBanding(
  datasetId: string,
  bandingByVar: Record<string, DisplayBandingSpec>
): void {
  try {
    localStorage.setItem(oneWayBandingKey(datasetId), JSON.stringify(bandingByVar));
  } catch {
    /* ignore quota */
  }
}

function oneWayViewKey(column: string, variantId: string | null | undefined): string {
  return variantId ? `${column}::${variantId}` : column;
}

interface OneWayVariantView {
  column: string;
  id: string;
  label: string;
  transform: TransformSpec;
}

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return (
    tag === "INPUT" ||
    tag === "TEXTAREA" ||
    tag === "SELECT" ||
    target.isContentEditable
  );
}

export function GLMStudio({
  activeDatasetId,
  onGoToData,
  settings,
  schemaEpoch = 0,
}: GLMStudioProps) {
  const cfg = settings ?? DEFAULT_SETTINGS_FALLBACK;
  const [datasetDetail, setDatasetDetail] = useState<DatasetDetail | null>(null);
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [activeModelDetail, setActiveModelDetail] = useState<ModelDetailResponse | null>(null);

  const [modelName, setModelName] = useState("Poisson Freq v1");
  const [draftLabel, setDraftLabel] = useState("Rascunho");
  const [editingDraftName, setEditingDraftName] = useState(false);
  const [draftNameInput, setDraftNameInput] = useState("");
  const draftLabelRef = useRef("Rascunho");
  draftLabelRef.current = draftLabel;
  const [family, setFamily] = useState<FamilyType>(cfg.default_family);
  const [link, setLink] = useState<LinkType>(cfg.default_link);
  const [tweediePower, setTweediePower] = useState(1.5);
  const [target, setTarget] = useState("");
  const [exposure, setExposure] = useState("");
  const [weight, setWeight] = useState("");
  const [variableConfigs, setVariableConfigs] = useState<
    Record<string, VariableModelingConfig>
  >({});
  const [featureOrder, setFeatureOrder] = useState<string[]>([]);
  const [expandedCols, setExpandedCols] = useState<Record<string, boolean>>({});
  const [levelsCache, setLevelsCache] = useState<Record<string, ColumnLevelsResponse>>({});
  const [standardizeNumeric, setStandardizeNumeric] = useState(cfg.default_standardize_numeric);
  const [robustSe, setRobustSe] = useState(cfg.default_robust_se);
  const [alpha, setAlpha] = useState(cfg.default_alpha);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showBuilder, setShowBuilder] = useState(true);
  const [leftCollapsed, setLeftCollapsed] = useState(false);
  const [showStructureDialog, setShowStructureDialog] = useState(false);
  const [showSaveDialog, setShowSaveDialog] = useState(false);
  const [pendingEditModelId, setPendingEditModelId] = useState<string | null>(null);
  const [leftWidth, setLeftWidth] = useState(360);
  const [builderListHeight, setBuilderListHeight] = useState(420);
  const [modelsListHeight, setModelsListHeight] = useState(192);
  const resizingCol = useRef(false);
  const resizingBuilder = useRef(false);
  const resizingModels = useRef(false);

  const [varReorderMode, setVarReorderMode] = useState(false);
  const [reorderVarId, setReorderVarId] = useState<string | null>(null);
  const [draggingVarId, setDraggingVarId] = useState<string | null>(null);
  const [modelReorderMode, setModelReorderMode] = useState(false);
  const [reorderModelId, setReorderModelId] = useState<string | null>(null);
  const [draggingModelId, setDraggingModelId] = useState<string | null>(null);
  const [modelOrder, setModelOrder] = useState<string[]>([]);

  const { notify } = useNotifications();
  const [validationIssues, setValidationIssues] = useState<ValidationIssue[]>([]);
  const [fitting, setFitting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [selectedVar, setSelectedVar] = useState<string | null>(null);
  const [selectedVariant, setSelectedVariant] = useState<OneWayVariantView | null>(null);
  const [diagnostic, setDiagnostic] = useState<OneWayDiagnosticResponse | null>(null);
  const [diagLoading, setDiagLoading] = useState(false);
  const [bandingByVar, setBandingByVar] = useState<Record<string, DisplayBandingSpec>>({});
  const bandingByVarRef = useRef<Record<string, DisplayBandingSpec>>({});
  bandingByVarRef.current = bandingByVar;
  const pendingStructureAfterEdit = useRef(false);
  const oneWaySectionRef = useRef<HTMLDivElement | null>(null);
  const draftSaveTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const skipNextDraftSave = useRef(false);

  /** Saved model currently being edited (overwrite target); null = fresh draft. */
  const [editingSourceId, setEditingSourceId] = useState<string | null>(null);
  const [editingSourceName, setEditingSourceName] = useState<string | null>(null);
  /** Whether builder has local changes vs last persisted draft builder. */
  const [draftDirty, setDraftDirty] = useState(false);
  const [hasFittedDraft, setHasFittedDraft] = useState(false);

  const [settingsColumn, setSettingsColumn] = useState<string | null>(null);
  const [variantDialog, setVariantDialog] = useState<{
    column: string;
    variantId: string | null;
  } | null>(null);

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

  const hydrateBuilderFromModel = useCallback(
    (detail: ModelDetailResponse, ds: DatasetDetail | null) => {
      if (!ds) return;
      const features = ds.schema.columns
        .filter((c) => c.role === "feature")
        .map((c) => ({ name: c.name, semantic_type: c.semantic_type }));
      const hydrated = hydrateConfigsFromSpec(
        detail.model.spec.terms,
        detail.model.spec.column_settings,
        features
      );
      const draft =
        detail.is_draft ||
        detail.model.id.startsWith("draft__") ||
        detail.model.name === "Rascunho";
      skipNextDraftSave.current = true;
      setVariableConfigs(hydrated);
      const termCols = [
        ...new Set(detail.model.spec.terms.map((t) => t.column)),
      ];
      const allFeatNames = features.map((f) => f.name);
      setFeatureOrder(mergeOrder(termCols, allFeatNames));
      setFamily(detail.model.family);
      setLink((detail.model.link as LinkType) || "auto");
      setTarget(detail.model.target);
      setExposure(detail.model.exposure ?? "");
      setWeight(detail.model.weight ?? "");
      setStandardizeNumeric(detail.model.spec.standardize_numeric);
      setRobustSe(detail.model.spec.robust_se);
      setAlpha(detail.model.spec.alpha);
      setModelName(draft ? draftLabelRef.current : detail.model.name);
      setTweediePower(detail.model.spec.tweedie_power ?? 1.5);
    },
    []
  );

  const applyDraftBuilderState = useCallback(
    (state: DraftBuilderState, ds: DatasetDetail) => {
      skipNextDraftSave.current = true;
      const restoredDraft =
        (state.draftLabel || state.modelName || "Rascunho").trim() || "Rascunho";
      setDraftLabel(restoredDraft);
      setModelName(state.modelName || restoredDraft);
      setFamily(state.family);
      setLink(state.link);
      setTweediePower(state.tweediePower);
      setTarget(state.target || ds.schema.columns.find((c) => c.role === "target")?.name || "");
      setExposure(state.exposure ?? "");
      setWeight(state.weight ?? "");
      setStandardizeNumeric(state.standardizeNumeric);
      setRobustSe(state.robustSe);
      setAlpha(state.alpha);
      setVariableConfigs(state.variableConfigs ?? {});
      const avail = ds.schema.columns
        .filter((c) => c.role !== "ignored")
        .map((c) => c.name);
      setFeatureOrder(mergeOrder(state.featureOrder ?? [], avail));
      setEditingSourceId(state.editingSourceId);
      if (state.editingSourceId) {
        setEditingSourceName(state.modelName);
      } else {
        setEditingSourceName(null);
      }
      if (state.selectedVar) setSelectedVar(state.selectedVar);
      setDraftDirty(false);
    },
    []
  );

  const buildDraftBuilderState = useCallback((): DraftBuilderState => {
    return {
      modelName,
      draftLabel,
      family,
      link,
      tweediePower,
      target,
      exposure,
      weight,
      standardizeNumeric,
      robustSe,
      alpha,
      variableConfigs,
      featureOrder,
      editingSourceId,
      selectedVar,
    };
  }, [
    modelName,
    draftLabel,
    family,
    link,
    tweediePower,
    target,
    exposure,
    weight,
    standardizeNumeric,
    robustSe,
    alpha,
    variableConfigs,
    featureOrder,
    editingSourceId,
    selectedVar,
  ]);

  const modelOrderKey = (datasetId: string) => `badge:modelOrder:${datasetId}`;

  const loadModelOrder = useCallback((datasetId: string): string[] => {
    try {
      const raw = localStorage.getItem(modelOrderKey(datasetId));
      if (!raw) return [];
      const parsed = JSON.parse(raw) as unknown;
      return Array.isArray(parsed) ? parsed.filter((x) => typeof x === "string") : [];
    } catch {
      return [];
    }
  }, []);

  const persistModelOrder = useCallback((datasetId: string, ids: string[]) => {
    try {
      localStorage.setItem(modelOrderKey(datasetId), JSON.stringify(ids));
    } catch {
      /* ignore quota */
    }
  }, []);

  const isDraftModelId = (id: string) => id.startsWith("draft__");

  /** Drafts always first; only saved models follow preferred order. */
  const pinDraftsFirst = useCallback(
    (ids: string[], list: ModelRecord[]) => {
      const byId = new Map(list.map((m) => [m.id, m]));
      const drafts = ids.filter((id) => {
        const m = byId.get(id);
        return m ? isDraftModelId(m.id) : isDraftModelId(id);
      });
      const saved = ids.filter((id) => {
        const m = byId.get(id);
        return m ? !isDraftModelId(m.id) : !isDraftModelId(id);
      });
      return [...drafts, ...saved];
    },
    []
  );

  const applyModelsWithOrder = useCallback(
    (list: ModelRecord[], preferred?: string[]) => {
      const base = preferred ?? modelOrder;
      const ids = pinDraftsFirst(
        mergeOrder(
          base,
          list.map((m) => m.id)
        ),
        list
      );
      const byId = new Map(list.map((m) => [m.id, m]));
      setModelOrder(ids);
      setModels(ids.map((id) => byId.get(id)!).filter(Boolean));
      if (activeDatasetId) persistModelOrder(activeDatasetId, ids);
    },
    [activeDatasetId, modelOrder, persistModelOrder, pinDraftsFirst]
  );

  /** Click a model: view diagnostics + load its terms into the Builder (no confirm). */
  const openModel = useCallback(
    async (modelId: string, preserveVar?: string | null) => {
      setError(null);
      try {
        const detail = await api.getModel(modelId);
        hydrateBuilderFromModel(detail, datasetDetail);
        setActiveModelDetail(detail);
        setShowBuilder(true);
        const draft = isDraftModelId(modelId) || Boolean(detail.is_draft);
        setHasFittedDraft(draft);
        if (draft) {
          setEditingSourceId(null);
          setEditingSourceName(null);
          setModelName(draftLabelRef.current);
        } else {
          setEditingSourceId(null);
          setEditingSourceName(null);
          setModelName(detail.model.name);
        }
        setDraftDirty(false);
        setSelectedVar((prev) =>
          pickPreservedVar(preserveVar !== undefined ? preserveVar : prev, detail, datasetDetail)
        );
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [datasetDetail, hydrateBuilderFromModel, pickPreservedVar]
  );

  const applyEditModel = useCallback(
    async (modelId: string) => {
      setPendingEditModelId(null);
      setError(null);
      try {
        const detail = await api.getModel(modelId);
        hydrateBuilderFromModel(detail, datasetDetail);
        setEditingSourceId(modelId);
        setEditingSourceName(detail.model.name);
        setModelName(detail.model.name);
        setActiveModelDetail(detail);
        setHasFittedDraft(false);
        setShowBuilder(true);
        setDraftDirty(true);
        if (pendingStructureAfterEdit.current) {
          pendingStructureAfterEdit.current = false;
          setShowStructureDialog(true);
        }
        setSelectedVar((prev) => pickPreservedVar(prev, detail, datasetDetail));
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [datasetDetail, hydrateBuilderFromModel, pickPreservedVar]
  );

  /** Edit button: confirm if a draft would be replaced, then load for overwrite/save. */
  const startEditingModel = useCallback(
    async (modelId: string) => {
      if (isDraftModelId(modelId)) {
        await openModel(modelId);
        return;
      }
      const hasDraftInList = models.some((m) => isDraftModelId(m.id));
      if (draftDirty || hasFittedDraft || hasDraftInList) {
        setPendingEditModelId(modelId);
        return;
      }
      await applyEditModel(modelId);
    },
    [draftDirty, hasFittedDraft, models, openModel, applyEditModel]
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
    setValidationIssues([]);

    Promise.all([api.getDataset(activeDatasetId), api.listModels(activeDatasetId)])
      .then(([ds, savedModels]) => {
        if (cancelled) return;
        setDatasetDetail(ds);
        const preferredOrder = loadModelOrder(activeDatasetId!);
        const orderedIds = pinDraftsFirst(
          mergeOrder(
            preferredOrder,
            savedModels.map((m) => m.id)
          ),
          savedModels
        );
        setModelOrder(orderedIds);
        if (activeDatasetId) persistModelOrder(activeDatasetId, orderedIds);
        const byId = new Map(savedModels.map((m) => [m.id, m]));
        setModels(orderedIds.map((id) => byId.get(id)!).filter(Boolean));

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
        setModelName("Rascunho");
        setDraftLabel("Rascunho");
        setEditingDraftName(false);
        setBandingByVar(loadOneWayBanding(activeDatasetId!));
        setFamily(cfg.default_family);
        setLink(cfg.default_link);
        setStandardizeNumeric(cfg.default_standardize_numeric);
        setRobustSe(cfg.default_robust_se);
        setAlpha(cfg.default_alpha);
        const initialConfigs: Record<string, VariableModelingConfig> = {};
        for (const col of cols) {
          if (col.role === "feature") {
            const cfg = makeVariableConfig(col.name, col.semantic_type);
            // First draft starts empty — user opts variables in.
            cfg.enabled = false;
            cfg.variants = cfg.variants.map((v) => ({ ...v, included: false }));
            initialConfigs[col.name] = cfg;
          }
        }
        setVariableConfigs(initialConfigs);
        setFeatureOrder(Object.keys(initialConfigs));
        setExpandedCols({});
        setEditingSourceId(null);
        setEditingSourceName(null);
        setDraftDirty(false);
        setHasFittedDraft(false);
        setShowBuilder(true);
        setVarReorderMode(false);
        setModelReorderMode(false);
        setReorderVarId(null);
        setReorderModelId(null);
        setSelectedVar(null);
        setSelectedVariant(null);

        // Restore draft builder + optional fitted draft; otherwise show latest saved model (view-only)
        Promise.all([
          api.getDraftBuilder(activeDatasetId!).catch(() => ({ state: null })),
          api.getDraft(activeDatasetId!).catch(() => null),
        ]).then(([builderRes, draftDetail]) => {
          if (cancelled) return;
          let restoredDraftName = "Rascunho";
          if (builderRes.state) {
            const state = builderRes.state as DraftBuilderState;
            applyDraftBuilderState(state, ds);
            restoredDraftName =
              (state.draftLabel || state.modelName || "Rascunho").trim() || "Rascunho";
          }
          if (draftDetail) {
            setActiveModelDetail(draftDetail);
            setHasFittedDraft(true);
            setModelName(restoredDraftName);
            setSelectedVar((prev) => pickPreservedVar(prev, draftDetail, ds));
          } else if (savedModels.length > 0) {
            api.getModel(savedModels[0].id).then((detail) => {
              if (cancelled) return;
              setActiveModelDetail(detail);
              setSelectedVar((prev) => pickPreservedVar(prev, detail, ds));
            });
          } else {
            setActiveModelDetail(null);
            setDiagnostic(null);
          }
        });
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      });

    return () => {
      cancelled = true;
    };
  }, [activeDatasetId, schemaEpoch]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!selectedVar || !activeDatasetId || !target) {
      setDiagnostic(null);
      return;
    }
    let cancelled = false;
    setDiagLoading(true);
    const variantView =
      selectedVariant && selectedVariant.column === selectedVar ? selectedVariant : null;
    const cfgVariant = variantView
      ? variableConfigs[selectedVar]?.variants.find((v) => v.id === variantView.id)
      : undefined;
    const variantPayload = variantView
      ? {
          variant_id: variantView.id,
          transform: cfgVariant?.transform ?? variantView.transform,
          label: cfgVariant?.label ?? variantView.label,
        }
      : null;
    const savedBanding =
      bandingByVarRef.current[oneWayViewKey(selectedVar, variantPayload?.variant_id)] ?? null;
    const request = activeModelDetail
      ? api.oneWayDiagnostic(
          activeModelDetail.model.id,
          selectedVar,
          savedBanding,
          variantPayload
            ? { variant_id: variantPayload.variant_id, transform: variantPayload.transform }
            : null
        )
      : api.oneWayUnivariate({
          dataset_id: activeDatasetId,
          variable: selectedVar,
          target,
          exposure: exposure || null,
          weight: weight || null,
          banding: savedBanding,
          variant_id: variantPayload?.variant_id ?? null,
          transform: variantPayload?.transform ?? null,
          variant_label: variantPayload?.label ?? null,
        });
    request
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
  }, [
    activeModelDetail?.model.id,
    selectedVar,
    selectedVariant,
    variableConfigs,
    activeDatasetId,
    target,
    exposure,
    weight,
  ]);

  const currentOneWayVariant = () => {
    if (!selectedVar || !selectedVariant || selectedVariant.column !== selectedVar) {
      return null;
    }
    const cfgVariant = variableConfigs[selectedVar]?.variants.find(
      (v) => v.id === selectedVariant.id
    );
    return {
      variant_id: selectedVariant.id,
      transform: cfgVariant?.transform ?? selectedVariant.transform,
      label: cfgVariant?.label ?? selectedVariant.label,
    };
  };

  const handleBandingChange = async (banding: DisplayBandingSpec) => {
    if (!selectedVar || !activeDatasetId || !target) return;
    const variantPayload = currentOneWayVariant();
    const bandingId = oneWayViewKey(selectedVar, variantPayload?.variant_id);
    setBandingByVar((prev) => {
      const next = { ...prev, [bandingId]: banding };
      persistOneWayBanding(activeDatasetId, next);
      return next;
    });
    setDiagLoading(true);
    try {
      const res = activeModelDetail
        ? await api.oneWayDiagnostic(
            activeModelDetail.model.id,
            selectedVar,
            banding,
            variantPayload
              ? { variant_id: variantPayload.variant_id, transform: variantPayload.transform }
              : null
          )
        : await api.oneWayUnivariate({
            dataset_id: activeDatasetId,
            variable: selectedVar,
            target,
            exposure: exposure || null,
            weight: weight || null,
            banding,
            variant_id: variantPayload?.variant_id ?? null,
            transform: variantPayload?.transform ?? null,
            variant_label: variantPayload?.label ?? null,
          });
      setDiagnostic(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDiagLoading(false);
    }
  };

  const handleBandingReset = async () => {
    if (!selectedVar || !activeDatasetId || !target) return;
    const variantPayload = currentOneWayVariant();
    const bandingId = oneWayViewKey(selectedVar, variantPayload?.variant_id);
    setBandingByVar((prev) => {
      const next = { ...prev };
      delete next[bandingId];
      persistOneWayBanding(activeDatasetId, next);
      return next;
    });
    setDiagLoading(true);
    try {
      const res = activeModelDetail
        ? await api.oneWayDiagnostic(
            activeModelDetail.model.id,
            selectedVar,
            null,
            variantPayload
              ? { variant_id: variantPayload.variant_id, transform: variantPayload.transform }
              : null
          )
        : await api.oneWayUnivariate({
            dataset_id: activeDatasetId,
            variable: selectedVar,
            target,
            exposure: exposure || null,
            weight: weight || null,
            variant_id: variantPayload?.variant_id ?? null,
            transform: variantPayload?.transform ?? null,
            variant_label: variantPayload?.label ?? null,
          });
      setDiagnostic(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDiagLoading(false);
    }
  };

  const candidateFeatures = useMemo(() => {
    if (!datasetDetail) return [];
    const cols = datasetDetail.schema.columns.filter(
      (c) => c.role !== "ignored" && c.name !== target && c.name !== exposure && c.name !== weight
    );
    const order = mergeOrder(
      featureOrder,
      cols.map((c) => c.name)
    );
    const byName = new Map(cols.map((c) => [c.name, c]));
    return order.map((name) => byName.get(name)!).filter(Boolean);
  }, [datasetDetail, target, exposure, weight, featureOrder]);

  const clearValidationFeedback = () => {
    // Spec changes clear the issue list; toast history stays in the notification center
    setValidationIssues([]);
  };

  const clearAllVariableSelections = useCallback(() => {
    setVariableConfigs((prev) => {
      const next: Record<string, VariableModelingConfig> = {};
      for (const [name, cfg] of Object.entries(prev)) {
        next[name] = {
          ...cfg,
          enabled: false,
          variants: cfg.variants.map((v) => ({ ...v, included: false })),
        };
      }
      return next;
    });
    setExpandedCols({});
  }, []);

  const buildSpec = useCallback((): ModelSpec | null => {
    if (!activeDatasetId || !target) return null;
    const terms = flattenIncludedTerms(variableConfigs, featureOrder).filter(
      (t) => t.column !== target && t.column !== exposure && t.column !== weight
    );
    const saveName = isDefaultDraftName(draftLabel) ? "Rascunho" : draftLabel.trim();
    return {
      dataset_id: activeDatasetId,
      name: saveName,
      family,
      link,
      tweedie_power: tweediePower,
      target,
      exposure: exposure || null,
      weight: weight || null,
      terms,
      column_settings: flattenColumnSettings(variableConfigs),
      standardize_numeric: standardizeNumeric,
      alpha,
      l1_ratio: 0.0,
      robust_se: robustSe,
      parent_model_id: editingSourceId,
    };
  }, [
    activeDatasetId,
    target,
    variableConfigs,
    featureOrder,
    exposure,
    weight,
    draftLabel,
    family,
    link,
    tweediePower,
    standardizeNumeric,
    alpha,
    robustSe,
    editingSourceId,
  ]);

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
        notify("Validação concluída: nenhum erro ou alerta. O modelo está pronto para treinar.", {
          tone: "ok",
        });
      } else if (nErr > 0) {
        notify(
          `Validação encontrou ${nErr} erro(s) bloqueante(s)${nWarn ? ` e ${nWarn} alerta(s)` : ""}. Corrija antes de treinar.`,
          { tone: "error" }
        );
      } else {
        notify(
          `Validação OK para treino, com ${nWarn} alerta(s) (níveis finos, nulos, etc.). Revise abaixo.`,
          { tone: "warn" }
        );
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      notify(msg, { tone: "error" });
    }
  };

  const handleFit = async () => {
    const spec = buildSpec();
    if (!spec) {
      setError("Defina o target (e o dataset) antes de treinar.");
      return;
    }
    setFitting(true);
    setError(null);
    clearValidationFeedback();
    try {
      const preserved = selectedVar;
      const res = await api.fitModel(spec);
      const nextVar =
        preserved &&
        datasetDetail?.schema.columns.some(
          (c) =>
            c.name === preserved &&
            c.role !== "ignored" &&
            c.name !== spec.target &&
            c.name !== spec.exposure &&
            c.name !== spec.weight
        )
          ? preserved
          : pickPreservedVar(preserved, res, datasetDetail);
      // Remount One-Way against the new draft fit (incl. intercept-only).
      setSelectedVar(null);
      setActiveModelDetail(res);
      setHasFittedDraft(true);
      setValidationIssues(res.model.warnings ?? []);
      setDraftDirty(true);
      const updatedList = await api.listModels(activeDatasetId!);
      applyModelsWithOrder(updatedList);
      setSelectedVar(nextVar);
      notify(
        spec.terms.length === 0
          ? "Rascunho treinado (só intercepto / média). Adicione variáveis quando quiser."
          : "Treino concluído. Explore o One-Way e salve quando gostar.",
        { tone: "ok" }
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      notify(msg, { tone: "error" });
    } finally {
      setFitting(false);
    }
  };

  const handleSaveConfirm = async (name: string, mode: "new" | "overwrite") => {
    if (!activeDatasetId) return;
    setSaving(true);
    setError(null);
    try {
      const preservedVar = selectedVar;
      const resolvedName = resolveSavedModelName(name, models);
      const res = await api.saveModel({
        dataset_id: activeDatasetId,
        name: resolvedName,
        mode,
        overwrite_model_id: mode === "overwrite" ? editingSourceId : null,
        parent_model_id: editingSourceId,
      });
      const updatedList = await api.listModels(activeDatasetId);
      const withoutDraft = updatedList.filter((m) => !isDraftModelId(m.id));
      applyModelsWithOrder(withoutDraft, [
        res.model.id,
        ...modelOrder.filter((id) => id !== res.model.id && !isDraftModelId(id)),
      ]);
      setShowSaveDialog(false);
      setEditingSourceId(null);
      setEditingSourceName(null);
      setHasFittedDraft(false);
      setDraftDirty(false);
      setDraftLabel("Rascunho");
      setEditingDraftName(false);
      skipNextDraftSave.current = true;
      // Select saved model so builder + charts hydrate like a list click.
      await openModel(res.model.id, preservedVar);
      notify(
        mode === "overwrite"
          ? `Modelo «${res.model.name}» sobrescrito.`
          : `Modelo «${res.model.name}» salvo.`,
        { tone: "ok" }
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      notify(msg, { tone: "error" });
    } finally {
      setSaving(false);
    }
  };

  const enterObserveOnly = useCallback(() => {
    skipNextDraftSave.current = true;
    setActiveModelDetail(null);
    setHasFittedDraft(false);
    setEditingSourceId(null);
    setEditingSourceName(null);
    setDraftDirty(false);
    setValidationIssues([]);
  }, []);

  const handleDeleteDraft = async () => {
    if (!activeDatasetId) return;
    try {
      try {
        await api.deleteDraft(activeDatasetId);
      } catch {
        const draftId = `draft__${activeDatasetId}`;
        await api.deleteModel(draftId).catch(() => undefined);
      }
      const updated = await api.listModels(activeDatasetId);
      applyModelsWithOrder(updated.filter((m) => !isDraftModelId(m.id)));
      clearAllVariableSelections();
      setModelName("Rascunho");
      setDraftLabel("Rascunho");
      setEditingDraftName(false);
      setEditingSourceId(null);
      setEditingSourceName(null);
      setShowBuilder(true);
      skipNextDraftSave.current = true;
      setFitting(true);
      setError(null);
      setDiagnostic(null);
      try {
        const spec = buildSpec();
        if (!spec) {
          enterObserveOnly();
          return;
        }
        const interceptSpec: ModelSpec = { ...spec, terms: [], column_settings: [] };
        const res = await api.fitModel(interceptSpec);
        const firstFeat =
          selectedVar &&
          datasetDetail?.schema.columns.some(
            (c) => c.name === selectedVar && c.role === "feature"
          )
            ? selectedVar
            : datasetDetail?.schema.columns.find((c) => c.role === "feature")?.name ??
              null;
        // Force One-Way reload even if the variable name is unchanged.
        setSelectedVar(null);
        setSelectedVariant(null);
        setActiveModelDetail(res);
        setHasFittedDraft(true);
        setValidationIssues(res.model.warnings ?? []);
        setDraftDirty(false);
        const listed = await api.listModels(activeDatasetId);
        applyModelsWithOrder(listed);
        setSelectedVar(firstFeat);
        notify("Rascunho reiniciado com modelo só de média (intercepto).", { tone: "ok" });
      } catch (err) {
        enterObserveOnly();
        const msg = err instanceof Error ? err.message : String(err);
        setError(msg);
        notify(msg, { tone: "error" });
      } finally {
        setFitting(false);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const startNewDraft = async () => {
    clearAllVariableSelections();
    setModelName("Rascunho");
    setDraftLabel("Rascunho");
    setEditingDraftName(false);
    setEditingSourceId(null);
    setEditingSourceName(null);
    setShowBuilder(true);
    skipNextDraftSave.current = true;
    setFitting(true);
    setError(null);
    setDiagnostic(null);
    try {
      const spec = buildSpec();
      if (!spec) {
        enterObserveOnly();
        setError("Defina o target antes de criar o rascunho.");
        return;
      }
      const interceptSpec: ModelSpec = { ...spec, terms: [], column_settings: [] };
      const res = await api.fitModel(interceptSpec);
      const firstFeat =
        datasetDetail?.schema.columns.find((c) => c.role === "feature")?.name ?? null;
      setSelectedVar(null);
      setSelectedVariant(null);
      setActiveModelDetail(res);
      setHasFittedDraft(true);
      setValidationIssues(res.model.warnings ?? []);
      setDraftDirty(false);
      const listed = await api.listModels(activeDatasetId!);
      applyModelsWithOrder(listed);
      setSelectedVar(firstFeat);
    } catch (err) {
      enterObserveOnly();
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      notify(msg, { tone: "error" });
    } finally {
      setFitting(false);
    }
  };

  const handleDeleteModel = async (id: string) => {
    try {
      if (isDraftModelId(id)) {
        await handleDeleteDraft();
        return;
      }
      await api.deleteModel(id);
      const updated = await api.listModels(activeDatasetId!);
      applyModelsWithOrder(updated);
      if (editingSourceId === id) {
        setEditingSourceId(null);
        setEditingSourceName(null);
      }
      if (activeModelDetail?.model.id === id) {
        if (updated.length > 0) {
          const nextId =
            mergeOrder(
              modelOrder.filter((x) => x !== id),
              updated.map((m) => m.id)
            )[0] ?? updated[0].id;
          await openModel(nextId, selectedVar);
        } else {
          enterObserveOnly();
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const moveFeature = useCallback((fromName: string, toName: string) => {
    setFeatureOrder((prev) => {
      const names = candidateFeatures.map((c) => c.name);
      const ordered = mergeOrder(prev, names);
      const from = ordered.indexOf(fromName);
      const to = ordered.indexOf(toName);
      if (from < 0 || to < 0) return prev;
      return moveItemInList(ordered, from, to);
    });
  }, [candidateFeatures]);

  const nudgeFeature = useCallback(
    (name: string, dir: -1 | 1) => {
      setFeatureOrder((prev) => {
        const names = candidateFeatures.map((c) => c.name);
        const ordered = mergeOrder(prev, names);
        const idx = ordered.indexOf(name);
        if (idx < 0) return prev;
        return moveItemInList(ordered, idx, idx + dir);
      });
    },
    [candidateFeatures]
  );

  const moveModel = useCallback(
    (fromId: string, toId: string) => {
      if (isDraftModelId(fromId) || isDraftModelId(toId)) return;
      setModels((prev) => {
        const drafts = prev.filter((m) => isDraftModelId(m.id));
        const saved = prev.filter((m) => !isDraftModelId(m.id));
        const ids = saved.map((m) => m.id);
        const from = ids.indexOf(fromId);
        const to = ids.indexOf(toId);
        if (from < 0 || to < 0) return prev;
        const nextSavedIds = moveItemInList(ids, from, to);
        const byId = new Map(saved.map((m) => [m.id, m]));
        const next = [
          ...drafts,
          ...nextSavedIds.map((id) => byId.get(id)!).filter(Boolean),
        ];
        const nextIds = next.map((m) => m.id);
        setModelOrder(nextIds);
        if (activeDatasetId) persistModelOrder(activeDatasetId, nextIds);
        return next;
      });
    },
    [activeDatasetId, persistModelOrder]
  );

  const nudgeModel = useCallback(
    (id: string, dir: -1 | 1) => {
      if (isDraftModelId(id)) return;
      setModels((prev) => {
        const drafts = prev.filter((m) => isDraftModelId(m.id));
        const saved = prev.filter((m) => !isDraftModelId(m.id));
        const ids = saved.map((m) => m.id);
        const idx = ids.indexOf(id);
        if (idx < 0) return prev;
        const nextSavedIds = moveItemInList(ids, idx, idx + dir);
        if (nextSavedIds === ids) return prev;
        const byId = new Map(saved.map((m) => [m.id, m]));
        const next = [
          ...drafts,
          ...nextSavedIds.map((x) => byId.get(x)!).filter(Boolean),
        ];
        const nextIds = next.map((m) => m.id);
        setModelOrder(nextIds);
        if (activeDatasetId) persistModelOrder(activeDatasetId, nextIds);
        return next;
      });
    },
    [activeDatasetId, persistModelOrder]
  );

  // Keyboard ↑↓ while in reorder mode
  useEffect(() => {
    if (!varReorderMode && !modelReorderMode) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
      const dir = e.key === "ArrowUp" ? (-1 as const) : (1 as const);
      if (varReorderMode && reorderVarId) {
        e.preventDefault();
        nudgeFeature(reorderVarId, dir);
      } else if (
        modelReorderMode &&
        reorderModelId &&
        !isDraftModelId(reorderModelId)
      ) {
        e.preventDefault();
        nudgeModel(reorderModelId, dir);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [
    varReorderMode,
    modelReorderMode,
    reorderVarId,
    reorderModelId,
    nudgeFeature,
    nudgeModel,
  ]);

  // Persist builder draft (debounced) so the user can build gradually
  useEffect(() => {
    if (!activeDatasetId || skipNextDraftSave.current) {
      skipNextDraftSave.current = false;
      return;
    }
    setDraftDirty(true);
    if (draftSaveTimer.current) clearTimeout(draftSaveTimer.current);
    draftSaveTimer.current = setTimeout(() => {
      void api.saveDraftBuilder(activeDatasetId, buildDraftBuilderState()).catch(() => {
        /* ignore transient save errors */
      });
    }, 600);
    return () => {
      if (draftSaveTimer.current) clearTimeout(draftSaveTimer.current);
    };
  }, [activeDatasetId, buildDraftBuilderState]);

  const ensureLevelsLoaded = useCallback(
    async (colName: string) => {
      if (!activeDatasetId || levelsCache[colName]) return;
      try {
        const res = await api.getColumnLevels(activeDatasetId, colName, exposure || null);
        setLevelsCache((prev) => ({ ...prev, [colName]: res }));
      } catch {
        // ignore
      }
    },
    [activeDatasetId, exposure, levelsCache]
  );

  const includedTermCount = useMemo(
    () => flattenIncludedTerms(variableConfigs).length,
    [variableConfigs]
  );

  const toggleRoot = (colName: string, semanticType: string) => {
    clearValidationFeedback();
    setVariableConfigs((prev) => {
      const existing = prev[colName] ?? makeVariableConfig(colName, semanticType);
      const currentlyOn = rootChecked(existing);
      if (currentlyOn) {
        return {
          ...prev,
          [colName]: {
            ...existing,
            enabled: false,
            variants: existing.variants.map((v) => ({ ...v, included: false })),
          },
        };
      }
      const variants =
        existing.variants.length > 0
          ? existing.variants.map((v, i) =>
              i === 0 || v.id === "basic" ? { ...v, included: true } : v
            )
          : [makeBasicVariant(semanticType)];
      // Ensure at least basic is included
      if (!variants.some((v) => v.included)) {
        variants[0] = { ...variants[0], included: true };
      }
      return {
        ...prev,
        [colName]: { ...existing, enabled: true, variants },
      };
    });
  };

  const toggleVariant = (colName: string, variantId: string) => {
    clearValidationFeedback();
    setVariableConfigs((prev) => {
      const cfg = prev[colName];
      if (!cfg || !cfg.enabled) return prev;
      const variants = cfg.variants.map((v) =>
        v.id === variantId ? { ...v, included: !v.included } : v
      );
      const anyOn = variants.some((v) => v.included);
      return {
        ...prev,
        [colName]: {
          ...cfg,
          enabled: anyOn ? true : false,
          variants,
        },
      };
    });
  };

  const selectVarForOneWay = (colName: string) => {
    setSelectedVar(colName);
    setSelectedVariant(null);
    setExpandedCols((prev) => ({ ...prev, [colName]: true }));
    requestAnimationFrame(() => {
      oneWaySectionRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  };

  const selectVariantForOneWay = (colName: string, variantId: string) => {
    const variant = variableConfigs[colName]?.variants.find((v) => v.id === variantId);
    if (!variant) return;
    setSelectedVar(colName);
    setSelectedVariant({
      column: colName,
      id: variant.id,
      label: variant.label,
      transform: variant.transform,
    });
    setExpandedCols((prev) => ({ ...prev, [colName]: true }));
    requestAnimationFrame(() => {
      oneWaySectionRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  };

  const saveVariant = (
    column: string,
    payload: Omit<TermVariant, "id"> & { id?: string }
  ) => {
    clearValidationFeedback();
    setVariableConfigs((prev) => {
      const cfg = prev[column];
      if (!cfg) return prev;
      if (payload.id) {
        return {
          ...prev,
          [column]: {
            ...cfg,
            enabled: true,
            variants: cfg.variants.map((v) =>
              v.id === payload.id
                ? {
                    ...v,
                    label: payload.label,
                    included: payload.included,
                    term_type: payload.term_type,
                    base_level: payload.base_level ?? null,
                    transform: payload.transform,
                  }
                : v
            ),
          },
        };
      }
      const id = newVariantId();
      return {
        ...prev,
        [column]: {
          ...cfg,
          enabled: true,
          variants: [
            ...cfg.variants,
            {
              id,
              label: payload.label,
              included: true,
              term_type: payload.term_type,
              base_level: payload.base_level ?? null,
              transform: payload.transform,
            },
          ],
        },
      };
    });
    setVariantDialog(null);
  };

  const modeledColumnSet = useMemo(
    () => new Set(activeModelDetail?.model.spec.terms.map((t) => t.column) ?? []),
    [activeModelDetail]
  );

  const nullPctMap = useMemo(() => {
    const map: Record<string, number> = {};
    for (const p of datasetDetail?.profiles ?? []) {
      map[p.name] = p.null_pct;
    }
    return map;
  }, [datasetDetail]);

  const variableOptions: VariableOption[] = useMemo(() => {
    if (!datasetDetail) return [];
    const blocked = new Set(
      activeModelDetail
        ? ([
            activeModelDetail.model.target,
            activeModelDetail.model.exposure,
            activeModelDetail.model.weight,
          ].filter(Boolean) as string[])
        : ([target, exposure, weight].filter(Boolean) as string[])
    );
    const paramByTerm = new Map<string, { p: number | null; se_pct: number | null }[]>();
    if (activeModelDetail) {
      for (const row of activeModelDetail.parameter_table) {
        if (row.term_type === "intercept" || row.is_base) continue;
        const key = row.source_column || row.term;
        const list = paramByTerm.get(key) ?? [];
        list.push({ p: row.p_value, se_pct: row.se_pct });
        paramByTerm.set(key, list);
      }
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
  }, [datasetDetail, activeModelDetail, modeledColumnSet, cfg, target, exposure, weight]);

  const handleFitRef = useRef(handleFit);
  handleFitRef.current = handleFit;
  const variableOptionsRef = useRef(variableOptions);
  variableOptionsRef.current = variableOptions;
  const selectedVarRef = useRef(selectedVar);
  selectedVarRef.current = selectedVar;
  const fittingRef = useRef(fitting);
  fittingRef.current = fitting;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "F8") {
        e.preventDefault();
        if (!fittingRef.current) void handleFitRef.current();
        return;
      }
      if (!e.ctrlKey || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
      if (isTypingTarget(e.target)) return;
      const names = variableOptionsRef.current.map((v) => v.name);
      if (names.length === 0) return;
      e.preventDefault();
      const dir = e.key === "ArrowLeft" ? -1 : 1;
      const current = selectedVarRef.current;
      const idx = current ? names.indexOf(current) : -1;
      const next = idx < 0 ? 0 : (idx + dir + names.length) % names.length;
      setSelectedVar(names[next]);
      setSelectedVariant(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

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

  const startColResize = (e: React.MouseEvent) => {
    e.preventDefault();
    resizingCol.current = true;
    const onMove = (ev: MouseEvent) => {
      if (!resizingCol.current) return;
      setLeftWidth(Math.min(560, Math.max(280, ev.clientX - 20)));
    };
    const onUp = () => {
      resizingCol.current = false;
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const startBuilderResize = (e: React.MouseEvent) => {
    e.preventDefault();
    resizingBuilder.current = true;
    const startY = e.clientY;
    const startH = builderListHeight;
    const onMove = (ev: MouseEvent) => {
      if (!resizingBuilder.current) return;
      setBuilderListHeight(Math.min(800, Math.max(240, startH + (ev.clientY - startY))));
    };
    const onUp = () => {
      resizingBuilder.current = false;
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const startModelsResize = (e: React.MouseEvent) => {
    e.preventDefault();
    resizingModels.current = true;
    const startY = e.clientY;
    const startH = modelsListHeight;
    const onMove = (ev: MouseEvent) => {
      if (!resizingModels.current) return;
      setModelsListHeight(Math.min(480, Math.max(96, startH + (ev.clientY - startY))));
    };
    const onUp = () => {
      resizingModels.current = false;
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const analyzingDraft =
    Boolean(activeModelDetail) &&
    (isDraftModelId(activeModelDetail!.model.id) ||
      Boolean(activeModelDetail!.is_draft));

  const viewingSavedOnly =
    Boolean(activeModelDetail) &&
    !analyzingDraft &&
    !editingSourceId;

  const hasDraftInList = models.some((m) => isDraftModelId(m.id));

  const commitDraftName = (raw: string) => {
    const next = isDefaultDraftName(raw) ? "Rascunho" : raw.trim();
    setDraftLabel(next);
    if (!viewingSavedOnly) setModelName(next);
    setEditingDraftName(false);
  };

  const beginDraftNameEdit = () => {
    setDraftNameInput(draftLabel);
    setEditingDraftName(true);
  };

  const draftActionButtons = (
    <div className="flex shrink-0 items-center gap-0.5">
      <button
        type="button"
        disabled={fitting}
        onClick={(e) => {
          e.stopPropagation();
          void handleFit();
        }}
        title={fitting ? "Treinando…" : "Treinar rascunho"}
        className="rounded-md bg-indigo-600 p-1.5 text-white hover:bg-indigo-700 disabled:opacity-50"
      >
        <Play className="h-3.5 w-3.5" />
      </button>
      <button
        type="button"
        disabled={saving || !hasFittedDraft}
        onClick={(e) => {
          e.stopPropagation();
          setShowSaveDialog(true);
        }}
        title={
          hasFittedDraft
            ? "Salvar o rascunho"
            : "Treine antes de salvar"
        }
        className="rounded-md bg-emerald-600 p-1.5 text-white hover:bg-emerald-700 disabled:opacity-50"
      >
        <Save className="h-3.5 w-3.5" />
      </button>
      <button
        type="button"
        title="Estrutura do modelo"
        onClick={(e) => {
          e.stopPropagation();
          setShowStructureDialog(true);
        }}
        className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
      >
        <Settings className="h-3.5 w-3.5" />
      </button>
      <button
        type="button"
        title="Excluir rascunho"
        onClick={(e) => {
          e.stopPropagation();
          void handleDeleteDraft();
        }}
        className="rounded-md p-1.5 text-slate-400 hover:bg-red-50 hover:text-red-600"
      >
        <Trash2 className="h-3.5 w-3.5" />
      </button>
    </div>
  );

  return (
    <div className="mx-auto flex max-w-[1600px] flex-col gap-5 p-5 lg:flex-row lg:items-start">
      {leftCollapsed ? (
        <aside className="flex w-10 shrink-0 flex-col items-center gap-2 pt-1">
          <button
            type="button"
            onClick={() => setLeftCollapsed(false)}
            title="Expandir painel"
            className="rounded-lg border border-slate-200 bg-white p-2 text-slate-600 shadow-xs hover:bg-slate-50 hover:text-slate-900"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
          <FolderOpen className="h-4 w-4 text-indigo-500" />
          <FilePenLine className="h-4 w-4 text-slate-400" />
        </aside>
      ) : (
      <aside className="relative w-full shrink-0 space-y-4 lg:w-auto">
        <div
          className="relative w-full space-y-4"
          style={{ width: leftWidth, maxWidth: "100%" }}
        >
        <div className="flex items-center justify-between gap-2 px-0.5">
          <span className="text-[10px] font-medium uppercase tracking-wide text-slate-400">
            Painel
          </span>
          <button
            type="button"
            onClick={() => setLeftCollapsed(true)}
            title="Recolher painel"
            className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 text-[11px] font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-800"
          >
            <PanelLeftClose className="h-3.5 w-3.5" />
            Recolher
          </button>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
          <div className="mb-2.5 flex items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-1.5">
              <FolderOpen className="h-4 w-4 shrink-0 text-indigo-600" />
              <h2 className="truncate text-xs font-bold uppercase tracking-wide text-slate-700">
                Modelos ({models.length})
              </h2>
            </div>
            <button
              type="button"
              onClick={() => {
                setModelReorderMode((v) => {
                  if (v) setReorderModelId(null);
                  return !v;
                });
                setVarReorderMode(false);
              }}
              title={modelReorderMode ? "Concluir ordenação" : "Ordenar modelos"}
              className={`rounded-md p-1.5 ${
                modelReorderMode
                  ? "bg-indigo-100 text-indigo-700"
                  : "text-slate-500 hover:bg-slate-100 hover:text-slate-800"
              }`}
            >
              {modelReorderMode ? (
                <Check className="h-3.5 w-3.5" />
              ) : (
                <ArrowUpDown className="h-3.5 w-3.5" />
              )}
            </button>
          </div>
          {modelReorderMode && (
            <div className="mb-2 rounded-md bg-indigo-50 px-2.5 py-1.5 text-[11px] text-indigo-800">
              Modo ordenação — arraste ou use ↑ ↓. Clique no ✓ para concluir.
            </div>
          )}
          <div
            className="space-y-1.5 overflow-y-auto rounded-md"
            style={{ height: modelsListHeight }}
          >
            {!hasDraftInList && !modelReorderMode && (
              <button
                type="button"
                disabled={fitting}
                onClick={() => void startNewDraft()}
                className="flex w-full items-center gap-2 rounded-lg border border-dashed border-indigo-300 bg-indigo-50/40 px-2.5 py-2.5 text-left transition hover:border-indigo-400 hover:bg-indigo-50 disabled:opacity-50"
              >
                <Plus className="h-4 w-4 shrink-0 text-indigo-600" />
                <div className="min-w-0 flex-1">
                  <div className="text-xs font-semibold text-indigo-800">
                    {fitting ? "Criando rascunho…" : "Criar rascunho"}
                  </div>
                  <div className="text-[10px] text-indigo-600/80">
                    Estima só a média; depois adicione variáveis
                  </div>
                </div>
                <Play className="h-3.5 w-3.5 shrink-0 text-indigo-600" />
              </button>
            )}
            {models.length === 0 && modelReorderMode ? (
              <p className="rounded-lg border border-dashed border-slate-200 p-3 text-center text-xs text-slate-400">
                Nenhum modelo para ordenar.
              </p>
            ) : (
              models.map((m, idx) => {
                const draft = isDraftModelId(m.id);
                const isViewing = activeModelDetail?.model.id === m.id;
                const selectedReorder = reorderModelId === m.id;
                if (modelReorderMode) {
                  const draftCount = models.filter((x) => isDraftModelId(x.id)).length;
                  const savedIdx = idx - draftCount;
                  const savedCount = models.length - draftCount;
                  if (draft) {
                    return (
                      <div
                        key={m.id}
                        className="flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-100/80 px-1.5 py-1.5 opacity-90"
                        title="Rascunho fica sempre no topo"
                      >
                        <span className="shrink-0 text-slate-300" aria-hidden>
                          <GripVertical className="h-4 w-4" />
                        </span>
                        <div className="min-w-0 flex-1">
                          <div className="truncate text-xs font-semibold text-slate-600">
                            {draftLabel}
                          </div>
                          <div className="text-[10px] text-slate-400">Fixado no topo</div>
                        </div>
                      </div>
                    );
                  }
                  return (
                    <div
                      key={m.id}
                      draggable
                      onDragStart={(e) => {
                        e.dataTransfer.setData("text/plain", m.id);
                        e.dataTransfer.effectAllowed = "move";
                        setDraggingModelId(m.id);
                        setReorderModelId(m.id);
                      }}
                      onDragOver={(e) => {
                        e.preventDefault();
                        e.dataTransfer.dropEffect = "move";
                      }}
                      onDrop={(e) => {
                        e.preventDefault();
                        const fromId = e.dataTransfer.getData("text/plain") || draggingModelId;
                        if (fromId && fromId !== m.id && !isDraftModelId(fromId)) {
                          moveModel(fromId, m.id);
                        }
                        setDraggingModelId(null);
                      }}
                      onDragEnd={() => setDraggingModelId(null)}
                      onClick={() => setReorderModelId(m.id)}
                      className={`flex cursor-grab items-center gap-1 rounded-lg border px-1.5 py-1.5 active:cursor-grabbing ${
                        selectedReorder
                          ? "border-indigo-400 bg-indigo-50/80"
                          : "border-slate-200 bg-white"
                      } ${draggingModelId === m.id ? "opacity-50" : ""}`}
                    >
                      <span className="shrink-0 text-slate-400" aria-hidden>
                        <GripVertical className="h-4 w-4" />
                      </span>
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-xs font-semibold text-slate-900">
                          {m.name}
                        </div>
                      </div>
                      <button
                        type="button"
                        disabled={savedIdx <= 0}
                        onClick={(e) => {
                          e.stopPropagation();
                          setReorderModelId(m.id);
                          nudgeModel(m.id, -1);
                        }}
                        className="rounded p-0.5 text-slate-500 hover:bg-slate-100 disabled:opacity-30"
                        title="Mover para cima"
                      >
                        <ArrowUp className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        disabled={savedIdx >= savedCount - 1}
                        onClick={(e) => {
                          e.stopPropagation();
                          setReorderModelId(m.id);
                          nudgeModel(m.id, 1);
                        }}
                        className="rounded p-0.5 text-slate-500 hover:bg-slate-100 disabled:opacity-30"
                        title="Mover para baixo"
                      >
                        <ArrowDown className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  );
                }
                return (
                  <div
                    key={m.id}
                    className={`group rounded-lg border px-2 py-2 transition ${
                      draft
                        ? isViewing
                          ? "border-slate-400 bg-slate-200/80"
                          : "border-slate-200 bg-slate-100/80 hover:bg-slate-200/70"
                        : isViewing
                          ? "border-indigo-300 bg-indigo-50/70"
                          : "border-transparent hover:border-slate-200 hover:bg-slate-50"
                    }`}
                  >
                    <div className="flex items-center gap-1">
                      <div className="min-w-0 flex-1 text-left">
                        {draft && editingDraftName ? (
                          <input
                            type="text"
                            autoFocus
                            value={draftNameInput}
                            aria-label="Nome do rascunho"
                            onChange={(e) => setDraftNameInput(e.target.value)}
                            onBlur={() => commitDraftName(draftNameInput)}
                            onClick={(e) => e.stopPropagation()}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") {
                                e.preventDefault();
                                commitDraftName(draftNameInput);
                              } else if (e.key === "Escape") {
                                e.preventDefault();
                                setEditingDraftName(false);
                              }
                            }}
                            className="w-full rounded border border-indigo-300 bg-white px-1.5 py-0.5 text-xs font-semibold text-slate-800 outline-none ring-2 ring-indigo-100"
                          />
                        ) : (
                          <button
                            type="button"
                            onClick={() => {
                              if (draft) {
                                beginDraftNameEdit();
                                void openModel(m.id, selectedVar);
                                return;
                              }
                              void openModel(m.id, selectedVar);
                            }}
                            className={`block w-full truncate text-left text-xs font-semibold ${
                              draft ? "text-slate-600" : "text-slate-900"
                            }`}
                            title={draft ? "Clique para nomear o rascunho" : m.name}
                          >
                            {draft ? draftLabel : m.name}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => void openModel(m.id, selectedVar)}
                          className="mt-0.5 flex w-full items-center gap-2 text-left text-[11px] tabular-nums text-slate-500"
                        >
                          <span className="uppercase">{m.family}</span>
                          <span>·</span>
                          <span>Dev {m.metrics.deviance_explained_pct.toFixed(1)}%</span>
                        </button>
                      </div>
                      {draft ? (
                        draftActionButtons
                      ) : (
                        <>
                          <button
                            type="button"
                            title="Editar no painel"
                            onClick={() => void startEditingModel(m.id)}
                            className="rounded p-1 text-slate-400 hover:bg-indigo-50 hover:text-indigo-700"
                          >
                            <Pencil className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            title="Estrutura do modelo"
                            onClick={() => {
                              pendingStructureAfterEdit.current = true;
                              if (
                                editingSourceId === m.id ||
                                (activeModelDetail?.model.id === m.id && !viewingSavedOnly)
                              ) {
                                pendingStructureAfterEdit.current = false;
                                setShowStructureDialog(true);
                                return;
                              }
                              void startEditingModel(m.id);
                            }}
                            className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-800"
                          >
                            <Settings className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            title="Excluir modelo"
                            onClick={() => void handleDeleteModel(m.id)}
                            className="rounded p-1 text-slate-400 opacity-0 hover:bg-red-50 hover:text-red-600 group-hover:opacity-100"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </div>
          <div
            role="separator"
            aria-orientation="horizontal"
            title="Arraste para alterar a altura da lista de modelos"
            onMouseDown={startModelsResize}
            className="mt-2 flex h-3 cursor-row-resize items-center justify-center rounded hover:bg-slate-100"
          >
            <div className="h-1 w-12 rounded-full bg-slate-300 hover:bg-slate-500" />
          </div>
        </div>

        <div className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <div className="flex items-center gap-2 border-b border-slate-100 pb-2">
            {analyzingDraft || !viewingSavedOnly ? (
              <FilePenLine
                className="h-4 w-4 shrink-0 text-slate-500"
                aria-label="Rascunho"
              />
            ) : (
              <BadgeCheck
                className="h-4 w-4 shrink-0 text-emerald-600"
                aria-label="Modelo salvo"
              />
            )}
            <div className="min-w-0 flex-1">
              <div className="truncate text-sm font-semibold text-slate-800">
                {viewingSavedOnly
                  ? (activeModelDetail?.model.name ?? modelName)
                  : editingSourceId
                    ? modelName
                    : draftLabel}
              </div>
            </div>
            <button
              type="button"
              onClick={() => setShowBuilder((v) => !v)}
              className="shrink-0 rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
              title={showBuilder ? "Recolher painel" : "Expandir painel"}
            >
              {showBuilder ? (
                <ChevronUp className="h-4 w-4" />
              ) : (
                <ChevronDown className="h-4 w-4" />
              )}
            </button>
          </div>

        {showBuilder && (
          <>
            {viewingSavedOnly && (
              <p className="rounded-md bg-slate-50 px-2.5 py-1.5 text-[11px] text-slate-600">
                Somente leitura — variáveis em destaque estão no modelo. Use o lápis na lista
                para editar num rascunho.
              </p>
            )}

            <div>
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold text-slate-600">
                  Variáveis Explicativas ({includedTermCount} termos)
                </span>
                <div className="flex items-center gap-0.5">
                  <button
                    type="button"
                    onClick={() => {
                      const next: Record<string, boolean> = {};
                      for (const col of candidateFeatures) next[col.name] = false;
                      setExpandedCols(next);
                    }}
                    title="Recolher todas as variáveis"
                    className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
                  >
                    <ChevronsUp className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const next: Record<string, boolean> = {};
                      for (const col of candidateFeatures) next[col.name] = true;
                      setExpandedCols(next);
                    }}
                    title="Expandir todas as variáveis"
                    className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
                  >
                    <ChevronsDown className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleValidate()}
                    disabled={viewingSavedOnly}
                    title="Debug: valida target, exposição e preditores (domínio, nulos, linearidade)."
                    className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800 disabled:opacity-40"
                  >
                    <Bug className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={viewingSavedOnly}
                    onClick={() => {
                      setVarReorderMode((v) => {
                        if (v) setReorderVarId(null);
                        return !v;
                      });
                      setModelReorderMode(false);
                    }}
                    title={
                      varReorderMode
                        ? "Concluir ordenação"
                        : "Ordenar variáveis"
                    }
                    className={`rounded-md p-1.5 ${
                      varReorderMode
                        ? "bg-indigo-100 text-indigo-700"
                        : "text-slate-500 hover:bg-slate-100 hover:text-slate-800"
                    } disabled:opacity-40`}
                  >
                    {varReorderMode ? (
                      <Check className="h-3.5 w-3.5" />
                    ) : (
                      <ArrowUpDown className="h-3.5 w-3.5" />
                    )}
                  </button>
                </div>
              </div>

              {varReorderMode && (
                <div className="mb-1.5 rounded-md bg-indigo-50 px-2.5 py-1.5 text-[11px] text-indigo-800">
                  Modo ordenação — arraste ou use ↑ ↓. Clique no ✓ para concluir.
                </div>
              )}

              <div
                className="space-y-1.5 overflow-y-auto rounded-lg border border-slate-200 bg-slate-50/70 p-2"
                style={{ height: builderListHeight }}
              >
                {candidateFeatures.map((col, idx) => {
                  const cfg =
                    variableConfigs[col.name] ??
                    makeVariableConfig(col.name, col.semantic_type);
                  const expanded =
                    expandedCols[col.name] ?? selectedVar === col.name;
                  return (
                    <VariableTermGroup
                      key={col.name}
                      config={cfg}
                      semanticType={col.semantic_type}
                      expanded={expanded}
                      selectedForOneWay={selectedVar === col.name}
                      selectedVariantId={
                        selectedVariant?.column === col.name ? selectedVariant.id : null
                      }
                      disabled={viewingSavedOnly}
                      reorderMode={varReorderMode && !viewingSavedOnly}
                      selectedForReorder={reorderVarId === col.name}
                      canMoveUp={idx > 0}
                      canMoveDown={idx < candidateFeatures.length - 1}
                      onToggleExpand={() =>
                        setExpandedCols((prev) => ({
                          ...prev,
                          [col.name]: !expanded,
                        }))
                      }
                      onToggleRoot={() => toggleRoot(col.name, col.semantic_type)}
                      onToggleVariant={(vid) => toggleVariant(col.name, vid)}
                      onClickName={() => selectVarForOneWay(col.name)}
                      onClickVariant={(vid) => selectVariantForOneWay(col.name, vid)}
                      onOpenSettings={() => setSettingsColumn(col.name)}
                      onEditVariant={(vid) =>
                        setVariantDialog({ column: col.name, variantId: vid })
                      }
                      onAddVariant={() =>
                        setVariantDialog({ column: col.name, variantId: null })
                      }
                      onSelectForReorder={() => setReorderVarId(col.name)}
                      onMoveUp={() => {
                        setReorderVarId(col.name);
                        nudgeFeature(col.name, -1);
                      }}
                      onMoveDown={() => {
                        setReorderVarId(col.name);
                        nudgeFeature(col.name, 1);
                      }}
                      dragging={draggingVarId === col.name}
                      onDragStart={(e) => {
                        e.dataTransfer.setData("text/plain", col.name);
                        e.dataTransfer.effectAllowed = "move";
                        setDraggingVarId(col.name);
                        setReorderVarId(col.name);
                      }}
                      onDragOver={(e) => {
                        e.preventDefault();
                        e.dataTransfer.dropEffect = "move";
                      }}
                      onDrop={(e) => {
                        e.preventDefault();
                        const from =
                          e.dataTransfer.getData("text/plain") || draggingVarId;
                        if (from && from !== col.name) moveFeature(from, col.name);
                        setDraggingVarId(null);
                      }}
                      onDragEnd={() => setDraggingVarId(null)}
                    />
                  );
                })}
              </div>
              <div
                role="separator"
                aria-orientation="horizontal"
                title="Arraste para alterar a altura"
                onMouseDown={startBuilderResize}
                className="mt-1 flex h-2 cursor-row-resize items-center justify-center"
              >
                <div className="h-1 w-10 rounded-full bg-slate-300 hover:bg-slate-400" />
              </div>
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
          </>
        )}
        </div>

        {/* Horizontal resize handle (desktop) */}
        <div
          role="separator"
          aria-orientation="vertical"
          title="Arraste para alterar a largura"
          onMouseDown={startColResize}
          className="absolute -right-2 top-0 hidden h-full w-3 cursor-col-resize lg:block"
        >
          <div className="mx-auto h-full w-1 rounded-full bg-transparent hover:bg-slate-300" />
        </div>
        </div>
      </aside>
      )}

      <section className="min-w-0 flex-1 space-y-4">
        {error && (
          <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs font-medium text-red-700">
            {error}
          </div>
        )}

        {activeModelDetail ? (
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
            <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-3">
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-base font-bold text-slate-900">
                    {analyzingDraft ? draftLabel : activeModelDetail.model.name}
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
        ) : (
          <div className="rounded-xl border border-dashed border-slate-300 bg-white px-4 py-6 text-center">
            <BarChart3 className="mx-auto h-8 w-8 text-slate-300" />
            <h3 className="mt-2 text-sm font-semibold text-slate-800">One-Way univariado</h3>
            <p className="mt-1 text-xs text-slate-500">
              Clique no nome de uma variável à esquerda para ver a curva observada. Treine um GLM
              para comparar estimado e efeito na base.
            </p>
          </div>
        )}

        <div ref={oneWaySectionRef} className="space-y-2">
          {!activeModelDetail && diagnostic?.univariate && (
            <div className="rounded-lg bg-amber-50 px-3 py-2 text-[11px] text-amber-800 ring-1 ring-amber-200">
              Modo univariado — treine o modelo para ver estimado e efeito na base.
            </div>
          )}
          <VariableSelector
            variables={variableOptions}
            selected={selectedVar}
            onSelect={(name) => {
              setSelectedVar(name);
              setSelectedVariant(null);
            }}
          />

          {diagnostic ? (
            <OneWayChart
              diagnostic={diagnostic}
              loading={diagLoading}
              onBandingChange={handleBandingChange}
              onBandingReset={() => void handleBandingReset()}
              confidenceLevel={cfg.confidence_level}
              showTableInitially={false}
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
      </section>

      {settingsColumn && variableConfigs[settingsColumn] && (
        <VariableSettingsDialog
          column={settingsColumn}
          termType={
            variableConfigs[settingsColumn].variants[0]?.term_type ??
            termTypeFromSemantic(
              datasetDetail.schema.columns.find((c) => c.name === settingsColumn)
                ?.semantic_type ?? "categorical"
            )
          }
          nullPct={nullPctMap[settingsColumn] ?? null}
          settings={variableConfigs[settingsColumn].settings}
          onClose={() => setSettingsColumn(null)}
          onSave={(settings: ColumnModelingSettings) => {
            setVariableConfigs((prev) => ({
              ...prev,
              [settingsColumn]: {
                ...prev[settingsColumn],
                settings,
              },
            }));
            setSettingsColumn(null);
            clearValidationFeedback();
          }}
        />
      )}

      {variantDialog && (() => {
        const col = datasetDetail.schema.columns.find(
          (c) => c.name === variantDialog.column
        );
        if (!col) return null;
        const cfg =
          variableConfigs[col.name] ?? makeVariableConfig(col.name, col.semantic_type);
        const numeric = isNumericContext(col.semantic_type, Boolean(canBeLinearMap[col.name]));
        const editing = variantDialog.variantId
          ? cfg.variants.find((v) => v.id === variantDialog.variantId) ?? null
          : null;
        return (
          <TermVariantDialog
            column={col.name}
            isNumeric={numeric}
            defaultTermType={termTypeFromSemantic(col.semantic_type)}
            levels={levelsCache[col.name] ?? null}
            levelsLoading={!levelsCache[col.name]}
            initial={editing}
            existingLabels={cfg.variants.map((v) => v.label)}
            onEnsureLevels={() => {
              void ensureLevelsLoaded(col.name);
            }}
            onClose={() => setVariantDialog(null)}
            onSave={(payload) => saveVariant(col.name, payload)}
          />
        );
      })()}

      {showStructureDialog && (
        <ModelStructureDialog
          modelName={modelName}
          family={family}
          link={link}
          tweediePower={tweediePower}
          target={target}
          exposure={exposure}
          weight={weight}
          standardizeNumeric={standardizeNumeric}
          robustSe={robustSe}
          alpha={alpha}
          showAdvanced={showAdvanced}
          columns={datasetDetail.schema.columns.map((c) => ({ name: c.name }))}
          onClose={() => setShowStructureDialog(false)}
          onChange={(patch) => {
            clearValidationFeedback();
            if ("modelName" in patch) {
              const next = String(patch.modelName);
              setModelName(next);
              setDraftLabel(isDefaultDraftName(next) ? "Rascunho" : next.trim());
            }
            if ("family" in patch) setFamily(patch.family as FamilyType);
            if ("link" in patch) setLink(patch.link as LinkType);
            if ("tweediePower" in patch) setTweediePower(Number(patch.tweediePower));
            if ("target" in patch) setTarget(String(patch.target));
            if ("exposure" in patch) setExposure(String(patch.exposure));
            if ("weight" in patch) setWeight(String(patch.weight));
            if ("standardizeNumeric" in patch)
              setStandardizeNumeric(Boolean(patch.standardizeNumeric));
            if ("robustSe" in patch) setRobustSe(Boolean(patch.robustSe));
            if ("alpha" in patch) setAlpha(Number(patch.alpha));
            if ("showAdvanced" in patch) setShowAdvanced(Boolean(patch.showAdvanced));
          }}
        />
      )}

      {showSaveDialog && (
        <SaveModelDialog
          defaultName={
            editingSourceName ||
            (isDefaultDraftName(draftLabel) ? nextModeloName(models) : draftLabel)
          }
          canOverwrite={Boolean(editingSourceId && !isDraftModelId(editingSourceId))}
          overwriteLabel={editingSourceName}
          onClose={() => setShowSaveDialog(false)}
          onSaveNew={(name) => void handleSaveConfirm(name, "new")}
          onOverwrite={(name) => void handleSaveConfirm(name, "overwrite")}
        />
      )}

      {pendingEditModelId && (
        <ConfirmDialog
          title="Substituir rascunho?"
          message="Há um rascunho em andamento. Editar este modelo substitui o rascunho atual no Builder."
          confirmLabel="Substituir rascunho"
          cancelLabel="Cancelar"
          onClose={() => {
            pendingStructureAfterEdit.current = false;
            setPendingEditModelId(null);
          }}
          onConfirm={() => void applyEditModel(pendingEditModelId)}
        />
      )}
    </div>
  );
}
