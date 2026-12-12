import { useEffect, useMemo, useRef, useState } from "react";
import { Search, Table2, X } from "lucide-react";
import type { AppSettings, ParameterRow } from "../types";

interface BetasPanelProps {
  allParameters: ParameterRow[];
  settings: AppSettings;
}

type SigLevel = "insignificant" | "borderline" | "ok" | null;

function significanceClass(row: ParameterRow, settings: AppSettings): SigLevel {
  if (row.is_base || row.term_type === "intercept") return null;
  const byP =
    row.p_value !== null &&
    (row.p_value >= settings.p_insignificant
      ? "insignificant"
      : row.p_value >= settings.p_borderline
        ? "borderline"
        : "ok");
  const bySe =
    row.se_pct !== null &&
    (row.se_pct > settings.se_pct_high
      ? "insignificant"
      : row.se_pct > settings.se_pct_medium
        ? "borderline"
        : "ok");

  const crit = settings.significance_criterion;
  if (crit === "pvalue") return byP || null;
  if (crit === "se_pct") return bySe || null;

  const ranks = { insignificant: 2, borderline: 1, ok: 0 } as const;
  const candidates = [byP, bySe].filter(Boolean) as ("insignificant" | "borderline" | "ok")[];
  if (candidates.length === 0) return null;
  return candidates.sort((a, b) => ranks[b] - ranks[a])[0];
}

function rowClass(sig: SigLevel, isBase: boolean): string {
  if (isBase) return "bg-emerald-50/40";
  if (sig === "insignificant") return "bg-red-50 border-l-4 border-l-red-500";
  if (sig === "borderline") return "bg-amber-50 border-l-4 border-l-amber-400";
  return "hover:bg-slate-50";
}

function SePctBadge({ sePct, isBase }: { sePct: number | null; isBase: boolean }) {
  if (isBase) {
    return (
      <span className="inline-flex rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
        BASE
      </span>
    );
  }
  if (sePct === null || !Number.isFinite(sePct)) {
    return <span className="text-slate-400">—</span>;
  }
  const color =
    sePct <= 25
      ? "bg-emerald-50 text-emerald-700 ring-emerald-200"
      : sePct <= 50
        ? "bg-amber-50 text-amber-700 ring-amber-200"
        : "bg-red-50 text-red-700 ring-red-200";
  return (
    <span className={`inline-flex rounded-full px-2 py-0.5 text-[11px] font-medium ring-1 ${color}`}>
      {sePct.toFixed(1)}%
    </span>
  );
}

/** Normalize accents for tolerant keyword matching. */
function fold(s: string): string {
  return s
    .normalize("NFD")
    .replace(/\p{M}/gu, "")
    .toLowerCase()
    .trim();
}

type RowCtx = { row: ParameterRow; sig: SigLevel };

type FieldKey = "p" | "se%" | "beta" | "rel" | "exp%" | "n";

function fieldValue(ctx: RowCtx, field: FieldKey): number | null {
  const { row } = ctx;
  switch (field) {
    case "p":
      return row.p_value;
    case "se%":
      return row.se_pct;
    case "beta":
      return row.beta;
    case "rel":
      return row.relativity;
    case "exp%":
      return row.exposure_pct;
    case "n":
      return row.n_obs;
  }
}

const FIELD_ALIASES: Record<string, FieldKey> = {
  p: "p",
  pvalue: "p",
  "p-valor": "p",
  pvalor: "p",
  se: "se%",
  "se%": "se%",
  sepct: "se%",
  beta: "beta",
  b: "beta",
  rel: "rel",
  relatividade: "rel",
  exp: "exp%",
  "exp%": "exp%",
  exposicao: "exp%",
  n: "n",
  obs: "n",
};

/** Comparison token like `p>0.05`, `se%>=50`, `|beta|<0.01`. */
const COMPARE_RE =
  /^(\|)?([a-z%\-]+)\s*(<=|>=|!=|<>|=|<|>)\s*(-?\d+(?:\.\d+)?)$/i;

function tokenMatcher(rawToken: string): ((ctx: RowCtx) => boolean) | null {
  const token = fold(rawToken);
  if (!token) return null;

  // Significance / status keywords
  const keywordMap: Record<string, (ctx: RowCtx) => boolean> = {
    insignificante: (c) => c.sig === "insignificant",
    insignificantes: (c) => c.sig === "insignificant",
    insig: (c) => c.sig === "insignificant",
    vermelho: (c) => c.sig === "insignificant",
    red: (c) => c.sig === "insignificant",
    quase: (c) => c.sig === "borderline",
    borderline: (c) => c.sig === "borderline",
    ambar: (c) => c.sig === "borderline",
    amber: (c) => c.sig === "borderline",
    significativo: (c) => c.sig === "ok",
    significativos: (c) => c.sig === "ok",
    sig: (c) => c.sig === "ok",
    ok: (c) => c.sig === "ok",
    verde: (c) => c.sig === "ok",
    base: (c) => c.row.is_base,
    intercept: (c) => c.row.term_type === "intercept" || fold(c.row.term) === "intercept",
    intercepto: (c) => c.row.term_type === "intercept" || fold(c.row.term) === "intercept",
    linear: (c) => c.row.term_type === "linear",
    categorica: (c) => c.row.term_type === "categorical",
    categorical: (c) => c.row.term_type === "categorical",
    cat: (c) => c.row.term_type === "categorical",
    ordinal: (c) => c.row.term_type === "ordinal",
    alerta: (c) => c.sig === "insignificant" || c.sig === "borderline",
    alertas: (c) => c.sig === "insignificant" || c.sig === "borderline",
  };
  if (token in keywordMap) return keywordMap[token];

  // Field comparisons
  const m = token.match(COMPARE_RE);
  if (m) {
    const abs = Boolean(m[1]);
    const field = FIELD_ALIASES[fold(m[2])];
    const op = m[3];
    const threshold = Number(m[4]);
    if (field && Number.isFinite(threshold)) {
      return (ctx) => {
        const raw = fieldValue(ctx, field);
        if (raw === null || !Number.isFinite(raw)) return false;
        const v = abs ? Math.abs(raw) : raw;
        switch (op) {
          case "<":
            return v < threshold;
          case "<=":
            return v <= threshold;
          case ">":
            return v > threshold;
          case ">=":
            return v >= threshold;
          case "!=":
          case "<>":
            return v !== threshold;
          default:
            return v === threshold;
        }
      };
    }
  }

  // Free-text substring across row labels
  return (ctx) => {
    const hay = fold(
      [
        ctx.row.term,
        ctx.row.level,
        ctx.row.term_type,
        ctx.row.scale_note,
        ctx.row.is_base ? "base" : "",
        ctx.sig ?? "",
      ].join(" ")
    );
    return hay.includes(token);
  };
}

function filterRows(rows: ParameterRow[], settings: AppSettings, query: string): ParameterRow[] {
  const tokens = query
    .split(/[\s,;]+/)
    .map((t) => t.trim())
    .filter(Boolean);
  if (tokens.length === 0) return rows;

  const matchers = tokens.map(tokenMatcher).filter(Boolean) as ((ctx: RowCtx) => boolean)[];
  return rows.filter((row) => {
    const ctx: RowCtx = { row, sig: significanceClass(row, settings) };
    return matchers.every((fn) => fn(ctx));
  });
}

const SUGGESTIONS = [
  { label: "insignificante", query: "insignificante" },
  { label: "alerta", query: "alerta" },
  { label: "base", query: "base" },
  { label: "p≥0.10", query: "p>=0.10" },
] as const;

/** Compact trigger + modal for the model beta table — sits in the model summary header. */
export function BetasPanel({ allParameters, settings }: BetasPanelProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const searchRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) {
      setQuery("");
      return;
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
      // Focus search with /
      if (e.key === "/" && document.activeElement !== searchRef.current) {
        e.preventDefault();
        searchRef.current?.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    // Defer focus so the modal is painted
    const t = window.setTimeout(() => searchRef.current?.focus(), 40);
    return () => {
      window.clearTimeout(t);
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = prev;
    };
  }, [open]);

  const filtered = useMemo(
    () => filterRows(allParameters, settings, query),
    [allParameters, settings, query]
  );

  const toggleSuggestion = (s: string) => {
    const parts = query
      .split(/[\s,;]+/)
      .map((t) => t.trim())
      .filter(Boolean);
    const folded = fold(s);
    const idx = parts.findIndex((p) => fold(p) === folded);
    if (idx >= 0) {
      parts.splice(idx, 1);
    } else {
      parts.push(s);
    }
    setQuery(parts.join(" "));
    searchRef.current?.focus();
  };

  const suggestionActive = (s: string) =>
    query
      .split(/[\s,;]+/)
      .map(fold)
      .includes(fold(s));

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="inline-flex items-center gap-1.5 rounded-lg bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 ring-1 ring-slate-200 transition hover:bg-slate-50"
      >
        <Table2 className="h-3.5 w-3.5 text-indigo-600" />
        Betas ({allParameters.length})
      </button>

      {open && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="betas-dialog-title"
          onClick={() => setOpen(false)}
        >
          <div
            className="flex max-h-[85vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl bg-white shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="shrink-0 space-y-2.5 border-b border-slate-200 px-5 py-3">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <h2 id="betas-dialog-title" className="text-sm font-bold text-slate-900">
                    Tabela de Betas
                  </h2>
                  <p className="text-[11px] text-slate-500">
                    {filtered.length === allParameters.length
                      ? `${allParameters.length} parâmetros`
                      : `${filtered.length} de ${allParameters.length} parâmetros`}
                    {" · "}vermelho = insignificante · âmbar = quase insignificante
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setOpen(false)}
                  className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
                  aria-label="Fechar"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <div className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 focus-within:border-indigo-400 focus-within:bg-white focus-within:ring-1 focus-within:ring-indigo-200">
                <Search className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                <input
                  ref={searchRef}
                  type="search"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Filtrar: nome, nível, insignificante, alerta, p>=0.10, se%>50…"
                  className="min-w-0 flex-1 bg-transparent text-xs text-slate-800 outline-none placeholder:text-slate-400"
                />
                {query && (
                  <button
                    type="button"
                    onClick={() => {
                      setQuery("");
                      searchRef.current?.focus();
                    }}
                    className="rounded p-0.5 text-slate-400 hover:bg-slate-200 hover:text-slate-700"
                    aria-label="Limpar filtro"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                {SUGGESTIONS.map((s) => {
                  const active = suggestionActive(s.query);
                  return (
                    <button
                      key={s.query}
                      type="button"
                      onClick={() => toggleSuggestion(s.query)}
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold transition ${
                        active
                          ? "bg-indigo-600 text-white"
                          : "bg-white text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50"
                      }`}
                    >
                      {s.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="min-h-0 flex-1 overflow-auto">
              {filtered.length === 0 ? (
                <div className="px-5 py-12 text-center text-xs text-slate-400">
                  Nenhum parâmetro corresponde ao filtro.
                </div>
              ) : (
                <table className="min-w-full divide-y divide-slate-200 text-xs">
                  <thead className="sticky top-0 bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 text-left font-semibold">Variável</th>
                      <th className="px-3 py-2 text-left font-semibold">Nível / Tipo</th>
                      <th className="px-3 py-2 text-right font-semibold">β</th>
                      <th className="px-3 py-2 text-right font-semibold">SE</th>
                      <th className="px-3 py-2 text-center font-semibold">SE %</th>
                      <th className="px-3 py-2 text-right font-semibold">p-valor</th>
                      <th className="px-3 py-2 text-right font-semibold">Relatividade</th>
                      <th className="px-3 py-2 text-right font-semibold">IC</th>
                      <th className="px-3 py-2 text-right font-semibold">% Exp</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 tabular-nums">
                    {filtered.map((row, idx) => {
                      const sig = significanceClass(row, settings);
                      return (
                        <tr
                          key={`${row.term}-${row.level}-${idx}`}
                          className={rowClass(sig, row.is_base)}
                        >
                          <td className="px-3 py-2 font-semibold text-slate-900">{row.term}</td>
                          <td className="px-3 py-2 text-slate-700">
                            {row.level}
                            {row.scale_note && (
                              <span className="ml-1.5 text-[10px] text-slate-400">
                                ({row.scale_note})
                              </span>
                            )}
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-slate-800">
                            {row.beta.toFixed(5)}
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-slate-600">
                            {row.se !== null ? row.se.toFixed(5) : "—"}
                          </td>
                          <td className="px-3 py-2 text-center">
                            <SePctBadge sePct={row.se_pct} isBase={row.is_base} />
                          </td>
                          <td className="px-3 py-2 text-right text-slate-600">
                            {row.p_value !== null
                              ? row.p_value < 0.0001
                                ? "<0.0001"
                                : row.p_value.toFixed(4)
                              : "—"}
                          </td>
                          <td className="px-3 py-2 text-right font-semibold text-emerald-800">
                            {row.relativity !== null ? row.relativity.toFixed(4) : "—"}
                          </td>
                          <td className="px-3 py-2 text-right text-slate-500">
                            {row.ci_low !== null && row.ci_high !== null
                              ? `[${row.ci_low.toFixed(3)}, ${row.ci_high.toFixed(3)}]`
                              : "—"}
                          </td>
                          <td className="px-3 py-2 text-right text-slate-600">
                            {row.exposure_pct.toFixed(1)}%
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
}

/** @deprecated Prefer BetasPanel — kept as alias during rename. */
export const FactorTable = BetasPanel;
