import { useEffect, useState } from "react";
import { X } from "lucide-react";
import type { AppSettings, OneWayDiagnosticResponse, ParameterRow } from "../types";

interface FactorTableProps {
  diagnostic: OneWayDiagnosticResponse | null;
  allParameters: ParameterRow[];
  settings: AppSettings;
  showOneWay: boolean;
  onToggleOneWay: () => void;
}

function significanceClass(
  row: ParameterRow,
  settings: AppSettings
): "insignificant" | "borderline" | "ok" | null {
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

function rowClass(sig: ReturnType<typeof significanceClass>, isBase: boolean): string {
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

function BetasTable({
  allParameters,
  settings,
}: {
  allParameters: ParameterRow[];
  settings: AppSettings;
}) {
  return (
    <div className="overflow-x-auto">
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
          {allParameters.map((row, idx) => {
            const sig = significanceClass(row, settings);
            return (
              <tr key={`${row.term}-${row.level}-${idx}`} className={rowClass(sig, row.is_base)}>
                <td className="px-3 py-2 font-semibold text-slate-900">{row.term}</td>
                <td className="px-3 py-2 text-slate-700">
                  {row.level}
                  {row.scale_note && (
                    <span className="ml-1.5 text-[10px] text-slate-400">({row.scale_note})</span>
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
    </div>
  );
}

export function FactorTable({
  diagnostic,
  allParameters,
  settings,
  showOneWay,
  onToggleOneWay,
}: FactorTableProps) {
  const [betasOpen, setBetasOpen] = useState(false);

  useEffect(() => {
    if (!betasOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setBetasOpen(false);
    };
    document.addEventListener("keydown", onKey);
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = prev;
    };
  }, [betasOpen]);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex gap-2">
          <button
            type="button"
            onClick={onToggleOneWay}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              showOneWay
                ? "bg-indigo-600 text-white shadow-xs"
                : "bg-white text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50"
            }`}
          >
            Tabela One-Way {showOneWay ? "▾" : "▸"}
          </button>
          <button
            type="button"
            onClick={() => setBetasOpen(true)}
            className="rounded-lg bg-white px-3 py-1.5 text-xs font-semibold text-slate-600 ring-1 ring-slate-200 transition hover:bg-slate-50"
          >
            Tabela de Betas ({allParameters.length})
          </button>
        </div>
        <span className="text-xs text-slate-500">
          Vermelho = insignificante · Âmbar = quase insignificante (configurável em Configurações)
        </span>
      </div>

      {showOneWay && diagnostic && (
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
          <div className="border-b border-slate-100 px-4 py-2 text-xs font-semibold text-slate-700">
            One-Way — {diagnostic.variable}
          </div>
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-3 py-2 text-left font-semibold">Faixa / Nível</th>
                  <th className="px-3 py-2 text-right font-semibold">Obs</th>
                  <th className="px-3 py-2 text-right font-semibold">Exposição</th>
                  <th className="px-3 py-2 text-right font-semibold">% Exp</th>
                  <th className="px-3 py-2 text-right font-semibold">Observado</th>
                  <th className="px-3 py-2 text-right font-semibold">Estimado</th>
                  <th className="px-3 py-2 text-right font-semibold">A / E</th>
                  <th className="px-3 py-2 text-right font-semibold">Relatividade</th>
                  <th className="px-3 py-2 text-right font-semibold">IC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {diagnostic.points.map((pt) => (
                  <tr
                    key={`${pt.band_index}-${pt.label}`}
                    className={pt.is_base ? "bg-emerald-50/40" : "hover:bg-slate-50"}
                  >
                    <td className="px-3 py-2 font-medium text-slate-900">
                      {pt.label}
                      {pt.is_base && (
                        <span className="ml-2 rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800">
                          BASE
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-right text-slate-600">
                      {pt.n_obs.toLocaleString("pt-BR")}
                    </td>
                    <td className="px-3 py-2 text-right text-slate-700">
                      {pt.exposure.toLocaleString("pt-BR", { maximumFractionDigits: 1 })}
                    </td>
                    <td className="px-3 py-2 text-right text-slate-600">
                      {pt.exposure_pct.toFixed(1)}%
                    </td>
                    <td className="px-3 py-2 text-right font-medium text-red-700">
                      {pt.observed.toFixed(5)}
                    </td>
                    <td className="px-3 py-2 text-right font-medium text-blue-700">
                      {pt.fitted_avg.toFixed(5)}
                    </td>
                    <td className="px-3 py-2 text-right text-slate-700">
                      {pt.actual_to_expected !== null ? pt.actual_to_expected.toFixed(3) : "—"}
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-emerald-800">
                      {pt.relativity !== null ? pt.relativity.toFixed(4) : "—"}
                    </td>
                    <td className="px-3 py-2 text-right text-slate-500">
                      {pt.rel_ci_low !== null && pt.rel_ci_high !== null
                        ? `[${pt.rel_ci_low.toFixed(3)}, ${pt.rel_ci_high.toFixed(3)}]`
                        : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {betasOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="betas-dialog-title"
          onClick={() => setBetasOpen(false)}
        >
          <div
            className="flex max-h-[85vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl bg-white shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-3 border-b border-slate-200 px-5 py-3">
              <div>
                <h2 id="betas-dialog-title" className="text-sm font-bold text-slate-900">
                  Tabela de Betas
                </h2>
                <p className="text-[11px] text-slate-500">
                  Parâmetros na escala original · {allParameters.length} linhas
                </p>
              </div>
              <button
                type="button"
                onClick={() => setBetasOpen(false)}
                className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
                aria-label="Fechar"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="min-h-0 flex-1 overflow-auto">
              <BetasTable allParameters={allParameters} settings={settings} />
            </div>
            <div className="border-t border-slate-100 px-5 py-2 text-[11px] text-slate-500">
              Vermelho = insignificante · Âmbar = quase insignificante
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
