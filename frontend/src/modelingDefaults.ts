import type {
  ColumnModelingSettings,
  MissingPolicy,
  TermSpec,
  TermType,
  TermVariant,
  TransformSpec,
  VariableModelingConfig,
} from "./types";

export function termTypeFromSemantic(semanticType: string): TermType {
  if (semanticType === "integer" || semanticType === "float") return "linear";
  if (semanticType === "ordinal") return "ordinal";
  return "categorical";
}

export function semanticLabel(semanticType: string): string {
  switch (semanticType) {
    case "integer":
      return "Inteira";
    case "float":
      return "Float";
    case "ordinal":
      return "Ordinal";
    default:
      return "Categórica";
  }
}

export function isNumericContext(
  semanticType: string,
  canBeLinear: boolean
): boolean {
  return semanticType === "integer" || semanticType === "float" || canBeLinear;
}

export function defaultMissingPolicy(termType: TermType): MissingPolicy {
  if (termType === "categorical" || termType === "ordinal") {
    return { strategy: "level", missing_level: "(Missing)", fill_value: null };
  }
  return { strategy: "impute_median", missing_level: "(Missing)", fill_value: null };
}

export function identityTransform(): TransformSpec {
  return {
    kind: "identity",
    degree: 2,
    clip_min: null,
    clip_max: null,
    group_map: null,
    expression: null,
  };
}

export function makeBasicVariant(semanticType: string): TermVariant {
  const termType = termTypeFromSemantic(semanticType);
  return {
    id: "basic",
    label: "Básico",
    included: true,
    term_type: termType,
    base_level: null,
    transform: identityTransform(),
  };
}

export function makeVariableConfig(
  column: string,
  semanticType: string
): VariableModelingConfig {
  const termType = termTypeFromSemantic(semanticType);
  return {
    column,
    enabled: true,
    settings: {
      column,
      missing: defaultMissingPolicy(termType),
    },
    variants: [makeBasicVariant(semanticType)],
  };
}

export function newVariantId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID().slice(0, 8);
  }
  return `v${Date.now().toString(36)}`;
}

export function defaultVariantLabel(transform: TransformSpec, termType: TermType): string {
  switch (transform.kind) {
    case "log":
      return "log(x)";
    case "log1p":
      return "log1p(x)";
    case "sqrt":
      return "sqrt(x)";
    case "poly":
      return `x^${transform.degree ?? 2}`;
    case "clip":
      return "Clip";
    case "group":
      return "Agrupamento";
    case "manual":
      return transform.expression ? `f(x)=${transform.expression}` : "Função";
    default:
      return termType === "linear" ? "Linear" : "Básico";
  }
}

export function mergeOrder(preferred: string[], available: string[]): string[] {
  const avail = new Set(available);
  const ordered = preferred.filter((id) => avail.has(id));
  const seen = new Set(ordered);
  for (const id of available) {
    if (!seen.has(id)) ordered.push(id);
  }
  return ordered;
}

export function moveItemInList<T>(list: T[], from: number, to: number): T[] {
  if (
    from === to ||
    from < 0 ||
    to < 0 ||
    from >= list.length ||
    to >= list.length
  ) {
    return list;
  }
  const next = [...list];
  const [item] = next.splice(from, 1);
  next.splice(to, 0, item);
  return next;
}

export function flattenIncludedTerms(
  configs: Record<string, VariableModelingConfig>,
  columnOrder?: string[]
): TermSpec[] {
  const terms: TermSpec[] = [];
  const values = columnOrder
    ? columnOrder
        .map((name) => configs[name])
        .filter((cfg): cfg is VariableModelingConfig => Boolean(cfg))
    : Object.values(configs);
  for (const cfg of values) {
    if (!cfg.enabled) continue;
    for (const v of cfg.variants) {
      if (!v.included) continue;
      terms.push({
        column: cfg.column,
        term_type: v.term_type,
        base_level: v.base_level ?? null,
        variant_id: v.id,
        label: v.label,
        transform: v.transform,
      });
    }
  }
  return terms;
}

export function flattenColumnSettings(
  configs: Record<string, VariableModelingConfig>
): ColumnModelingSettings[] {
  return Object.values(configs)
    .filter((c) => c.enabled || c.variants.some((v) => v.included))
    .map((c) => c.settings);
}

/** Rebuild UI configs from a saved ModelSpec (hydration). */
export function hydrateConfigsFromSpec(
  terms: TermSpec[],
  columnSettings: ColumnModelingSettings[] | undefined,
  allFeatureColumns: { name: string; semantic_type: string }[]
): Record<string, VariableModelingConfig> {
  const settingsByCol = new Map(
    (columnSettings ?? []).map((s) => [s.column, s] as const)
  );
  const byCol = new Map<string, TermSpec[]>();
  for (const t of terms) {
    const list = byCol.get(t.column) ?? [];
    list.push(t);
    byCol.set(t.column, list);
  }

  const result: Record<string, VariableModelingConfig> = {};
  for (const col of allFeatureColumns) {
    const saved = byCol.get(col.name);
    if (!saved || saved.length === 0) {
      const cfg = makeVariableConfig(col.name, col.semantic_type);
      cfg.enabled = false;
      cfg.variants = cfg.variants.map((v) => ({ ...v, included: false }));
      if (settingsByCol.has(col.name)) {
        cfg.settings = settingsByCol.get(col.name)!;
      }
      result[col.name] = cfg;
      continue;
    }
    const termType = saved[0].term_type;
    result[col.name] = {
      column: col.name,
      enabled: true,
      settings: settingsByCol.get(col.name) ?? {
        column: col.name,
        missing: defaultMissingPolicy(termType),
      },
      variants: saved.map((t) => ({
        id: t.variant_id ?? "basic",
        label: t.label ?? "Básico",
        included: true,
        term_type: t.term_type,
        base_level: t.base_level ?? null,
        transform: t.transform ?? identityTransform(),
      })),
    };
  }
  return result;
}

export function rootChecked(cfg: VariableModelingConfig): boolean {
  return cfg.enabled && cfg.variants.some((v) => v.included);
}

export function transformSummary(v: TermVariant): string {
  const t = v.transform;
  if (t.kind === "identity") return v.term_type === "linear" ? "linear" : v.term_type;
  if (t.kind === "poly") return `x^${t.degree ?? 2}`;
  if (t.kind === "log") return "log(x)";
  if (t.kind === "log1p") return "log1p(x)";
  if (t.kind === "sqrt") return "sqrt(x)";
  if (t.kind === "clip") return "clip(x)";
  if (t.kind === "group") {
    const n = new Set(Object.values(t.group_map ?? {})).size;
    return `grupos(${n})`;
  }
  if (t.kind === "manual") {
    return t.expression ? `f(${t.expression})` : "função";
  }
  return t.kind;
}
