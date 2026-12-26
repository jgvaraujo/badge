import { useEffect, useMemo, useState } from "react";
import { X } from "lucide-react";
import type {
  ColumnLevelsResponse,
  TermType,
  TermVariant,
  TransformKind,
  TransformSpec,
} from "../types";
import { defaultVariantLabel, identityTransform } from "../modelingDefaults";

interface TermVariantDialogProps {
  column: string;
  isNumeric: boolean;
  defaultTermType: TermType;
  levels: ColumnLevelsResponse | null;
  levelsLoading?: boolean;
  initial?: TermVariant | null;
  existingLabels: string[];
  onEnsureLevels: () => void;
  onSave: (variant: Omit<TermVariant, "id"> & { id?: string }) => void;
  onClose: () => void;
}

const NUMERIC_KINDS: { value: TransformKind; label: string }[] = [
  { value: "identity", label: "Identidade (linear)" },
  { value: "log", label: "log(x)" },
  { value: "log1p", label: "log1p(x)" },
  { value: "sqrt", label: "sqrt(x)" },
  { value: "poly", label: "Polinômio" },
  { value: "clip", label: "Somente clip (min/max)" },
  { value: "manual", label: "Função (expressão em x)" },
];

export function TermVariantDialog({
  column,
  isNumeric,
  defaultTermType,
  levels,
  levelsLoading,
  initial,
  existingLabels,
  onEnsureLevels,
  onSave,
  onClose,
}: TermVariantDialogProps) {
  const editing = Boolean(initial);
  const [label, setLabel] = useState(initial?.label ?? "");
  const [kind, setKind] = useState<TransformKind>(
    initial?.transform.kind ?? (isNumeric ? "identity" : "group")
  );
  const [degree, setDegree] = useState(initial?.transform.degree ?? 2);
  const [clipMin, setClipMin] = useState<string>(
    initial?.transform.clip_min != null ? String(initial.transform.clip_min) : ""
  );
  const [clipMax, setClipMax] = useState<string>(
    initial?.transform.clip_max != null ? String(initial.transform.clip_max) : ""
  );
  const [expression, setExpression] = useState(initial?.transform.expression ?? "log(x + 1)");
  const [baseLevel, setBaseLevel] = useState(initial?.base_level ?? "");
  const [groupMap, setGroupMap] = useState<Record<string, string>>(
    () => initial?.transform.group_map ?? {}
  );
  const [selectedLevels, setSelectedLevels] = useState<string[]>([]);
  const [mergeName, setMergeName] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!isNumeric) onEnsureLevels();
  }, [isNumeric, onEnsureLevels]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const levelList = levels?.levels ?? [];

  const effectiveGroup = useMemo(() => {
    const map: Record<string, string> = {};
    for (const l of levelList) {
      map[l.level] = groupMap[l.level] ?? l.level;
    }
    return map;
  }, [levelList, groupMap]);

  const groupPreview = useMemo(() => {
    const buckets = new Map<string, string[]>();
    for (const [lvl, grp] of Object.entries(effectiveGroup)) {
      const list = buckets.get(grp) ?? [];
      list.push(lvl);
      buckets.set(grp, list);
    }
    return [...buckets.entries()].sort((a, b) => a[0].localeCompare(b[0]));
  }, [effectiveGroup]);

  const resolvedGroupMap = (): Record<string, string> => {
    const map: Record<string, string> = { ...groupMap };
    for (const l of levelList) {
      map[l.level] = groupMap[l.level] ?? map[l.level] ?? l.level;
    }
    if (selectedLevels.length >= 2) {
      const name = mergeName.trim() || selectedLevels.join("+");
      for (const lvl of selectedLevels) map[lvl] = name;
    }
    return map;
  };

  const buildTransform = (): TransformSpec => {
    const clip_min = clipMin === "" ? null : Number(clipMin);
    const clip_max = clipMax === "" ? null : Number(clipMax);
    if (!isNumeric) {
      const map = resolvedGroupMap();
      const remapped = Object.entries(map).some(([k, v]) => k !== v);
      if (!remapped) {
        return identityTransform();
      }
      return {
        kind: "group",
        degree: 2,
        clip_min: null,
        clip_max: null,
        group_map: { ...map },
        expression: null,
      };
    }
    if (kind === "identity" && !clipMin && !clipMax) {
      return identityTransform();
    }
    return {
      kind,
      degree: kind === "poly" ? degree : 2,
      clip_min: Number.isFinite(clip_min as number) ? clip_min : null,
      clip_max: Number.isFinite(clip_max as number) ? clip_max : null,
      group_map: null,
      expression: kind === "manual" ? expression.trim() : null,
    };
  };

  const handleSave = () => {
    if (isNumeric && kind === "manual" && !expression.trim()) {
      setError("Informe uma expressão em x (ex.: log(x + 1) + 2).");
      return;
    }
    if (!isNumeric && levelsLoading) {
      setError("Aguarde o carregamento dos níveis para salvar o agrupamento.");
      return;
    }
    const transform = buildTransform();
    const term_type: TermType = isNumeric ? "linear" : defaultTermType;
    const finalLabel =
      label.trim() ||
      defaultVariantLabel(transform, term_type);
    if (
      existingLabels
        .filter((l) => !initial || l !== initial.label)
        .includes(finalLabel)
    ) {
      setError(`Já existe uma variante com o rótulo "${finalLabel}".`);
      return;
    }
    if (
      clipMin !== "" &&
      clipMax !== "" &&
      Number(clipMin) > Number(clipMax)
    ) {
      setError("clip_min deve ser ≤ clip_max.");
      return;
    }
    onSave({
      id: initial?.id,
      label: finalLabel,
      included: initial?.included ?? true,
      term_type,
      base_level: !isNumeric && baseLevel ? baseLevel : null,
      transform,
    });
  };

  const toggleSelect = (lvl: string) => {
    setSelectedLevels((prev) =>
      prev.includes(lvl) ? prev.filter((x) => x !== lvl) : [...prev, lvl]
    );
  };

  const mergeSelected = () => {
    if (selectedLevels.length < 2) {
      setError("Selecione pelo menos 2 níveis para agrupar.");
      return;
    }
    const name = mergeName.trim() || selectedLevels.join("+");
    setGroupMap((prev) => {
      const next = { ...prev };
      for (const lvl of selectedLevels) next[lvl] = name;
      return next;
    });
    setSelectedLevels([]);
    setMergeName("");
    setError(null);
  };

  const resetGroups = () => {
    setGroupMap({});
    setSelectedLevels([]);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4">
      <div
        role="dialog"
        aria-modal="true"
        className="flex max-h-[90vh] w-full max-w-lg flex-col rounded-xl bg-white shadow-xl ring-1 ring-slate-200"
      >
        <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              {editing ? "Editar variante" : "Nova variante"} — {column}
            </h2>
            <p className="text-[11px] text-slate-500">
              {isNumeric
                ? "Transformação contínua (log, sqrt, polinômio, limites)"
                : "Agrupamento dinâmico de níveis categóricos"}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 overflow-y-auto px-4 py-4">
          <div>
            <label className="mb-1 block text-[11px] font-semibold text-slate-600">
              Rótulo da variante
            </label>
            <input
              type="text"
              value={label}
              placeholder="Auto a partir da transformação"
              onChange={(e) => setLabel(e.target.value)}
              className="w-full rounded-md border border-slate-200 px-2 py-1.5 text-xs"
            />
          </div>

          {isNumeric ? (
            <>
              <div>
                <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                  Transformação
                </label>
                <select
                  value={kind}
                  onChange={(e) => setKind(e.target.value as TransformKind)}
                  className="w-full rounded-md border border-slate-200 bg-white px-2 py-1.5 text-xs"
                >
                  {NUMERIC_KINDS.map((k) => (
                    <option key={k.value} value={k.value}>
                      {k.label}
                    </option>
                  ))}
                </select>
              </div>

              {kind === "poly" && (
                <div>
                  <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                    Grau do polinômio
                  </label>
                  <select
                    value={degree}
                    onChange={(e) => setDegree(Number(e.target.value))}
                    className="w-full rounded-md border border-slate-200 bg-white px-2 py-1.5 text-xs"
                  >
                    <option value={2}>2</option>
                    <option value={3}>3</option>
                    <option value={4}>4</option>
                    <option value={5}>5</option>
                  </select>
                </div>
              )}

              {kind === "manual" && (
                <div>
                  <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                    Expressão em x
                  </label>
                  <input
                    type="text"
                    value={expression}
                    onChange={(e) => setExpression(e.target.value)}
                    placeholder="log(x + 1) + 2"
                    spellCheck={false}
                    className="w-full rounded-md border border-slate-200 px-2 py-1.5 font-mono text-xs"
                  />
                  <p className="mt-1 text-[10px] text-slate-500">
                    Operadores: + − * / ** · Funções: log, log1p, exp, sqrt, abs, min, max, clip,
                    pow. Apenas a variável <code className="font-mono">x</code>.
                  </p>
                </div>
              )}

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                    Clip mín (opcional)
                  </label>
                  <input
                    type="number"
                    value={clipMin}
                    onChange={(e) => setClipMin(e.target.value)}
                    className="w-full rounded-md border border-slate-200 px-2 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                    Clip máx (opcional)
                  </label>
                  <input
                    type="number"
                    value={clipMax}
                    onChange={(e) => setClipMax(e.target.value)}
                    className="w-full rounded-md border border-slate-200 px-2 py-1.5 text-xs"
                  />
                </div>
              </div>
              <p className="text-[10px] text-slate-500">
                Limites são aplicados antes de log/sqrt/poly para respeitar o domínio.
              </p>
            </>
          ) : (
            <>
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold text-slate-600">
                  Níveis {levelsLoading ? "(carregando…)" : `(${levelList.length})`}
                </span>
                <button
                  type="button"
                  onClick={resetGroups}
                  className="text-[11px] text-indigo-600 hover:underline"
                >
                  Resetar grupos
                </button>
              </div>

              <div className="max-h-40 space-y-1 overflow-y-auto rounded-lg border border-slate-200 p-2">
                {levelList.map((l) => {
                  const grp = effectiveGroup[l.level] ?? l.level;
                  const selected = selectedLevels.includes(l.level);
                  return (
                    <label
                      key={l.level}
                      className={`flex cursor-pointer items-center gap-2 rounded px-1.5 py-1 text-[11px] ${
                        selected ? "bg-indigo-50" : "hover:bg-slate-50"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={selected}
                        onChange={() => toggleSelect(l.level)}
                        className="rounded border-slate-300 text-indigo-600"
                      />
                      <span className="min-w-0 flex-1 truncate font-medium text-slate-800">
                        {l.level}
                      </span>
                      <span className="shrink-0 text-slate-400">
                        {l.exposure_pct.toFixed(0)}%
                      </span>
                      <span className="shrink-0 rounded bg-slate-100 px-1.5 py-0.5 text-[10px] text-slate-600">
                        → {grp}
                      </span>
                    </label>
                  );
                })}
                {!levelsLoading && levelList.length === 0 && (
                  <p className="text-[11px] text-slate-400">Nenhum nível disponível.</p>
                )}
              </div>

              <div className="flex items-end gap-2">
                <div className="min-w-0 flex-1">
                  <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                    Nome do grupo
                  </label>
                  <input
                    type="text"
                    value={mergeName}
                    onChange={(e) => setMergeName(e.target.value)}
                    placeholder="Ex.: Rare / Other"
                    className="w-full rounded-md border border-slate-200 px-2 py-1.5 text-xs"
                  />
                </div>
                <button
                  type="button"
                  onClick={mergeSelected}
                  className="rounded-md bg-slate-800 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-slate-700"
                >
                  Agrupar
                </button>
              </div>

              <div>
                <div className="mb-1 text-[11px] font-semibold text-slate-600">
                  Preview dos grupos ({groupPreview.length})
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {groupPreview.map(([grp, members]) => (
                    <span
                      key={grp}
                      className="rounded-md bg-slate-100 px-2 py-0.5 text-[10px] text-slate-700"
                      title={members.join(", ")}
                    >
                      {grp} ({members.length})
                    </span>
                  ))}
                </div>
              </div>

              <div>
                <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                  Nível base
                </label>
                <select
                  value={baseLevel}
                  onChange={(e) => setBaseLevel(e.target.value)}
                  className="w-full rounded-md border border-slate-200 bg-white px-2 py-1.5 text-xs"
                >
                  <option value="">Auto (maior exposição)</option>
                  {[...new Set(Object.values(effectiveGroup))].map((g) => (
                    <option key={g} value={g}>
                      {g}
                    </option>
                  ))}
                </select>
              </div>
            </>
          )}

          {error && (
            <p className="rounded-md bg-rose-50 px-2 py-1.5 text-[11px] text-rose-700">{error}</p>
          )}
        </div>

        <div className="flex justify-end gap-2 border-t border-slate-100 px-4 py-3">
          <button
            type="button"
            onClick={onClose}
            className="rounded-md px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
          >
            Cancelar
          </button>
          <button
            type="button"
            onClick={handleSave}
            className="rounded-md bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
          >
            {editing ? "Salvar" : "Criar variante"}
          </button>
        </div>
      </div>
    </div>
  );
}
