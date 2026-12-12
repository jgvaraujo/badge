import { useState } from "react";
import type { OneWayDiagnosticResponse, ParameterRow } from "../types";

interface FactorTableProps {
  diagnostic: OneWayDiagnosticResponse | null;
  allParameters: ParameterRow[];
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

export function FactorTable({ diagnostic, allParameters }: FactorTableProps) {
  const [tab, setTab] = useState<"one_way" | "beta_page">("one_way");

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-2.5">
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => setTab("one_way")}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              tab === "one_way"
                ? "bg-indigo-50 text-indigo-700"
                : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            }`}
          >
            Tabela One-Way ({diagnostic?.variable ?? "—"})
          </button>
          <button
            type="button"
            onClick={() => setTab("beta_page")}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              tab === "beta_page"
                ? "bg-indigo-50 text-indigo-700"
                : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            }`}
          >
            Beta Page Completa ({allParameters.length} parâmetros)
          </button>
        </div>
        <span className="text-xs text-slate-500">
          SE%: <span className="font-medium text-emerald-700">≤25%</span> confiável ·{" "}
          <span className="font-medium text-amber-700">25–50%</span> atenção ·{" "}
          <span className="font-medium text-red-700">&gt;50%</span> incerto
        </span>
      </div>

      <div className="overflow-x-auto">
        {tab === "one_way" && diagnostic ? (
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="px-3 py-2 text-left font-semibold">Faixa / Nível</th>
                <th className="px-3 py-2 text-right font-semibold">Obs</th>
                <th className="px-3 py-2 text-right font-semibold">Exposição</th>
                <th className="px-3 py-2 text-right font-semibold">% Exp</th>
                <th className="px-3 py-2 text-right font-semibold">Observado</th>
                <th className="px-3 py-2 text-right font-semibold">Estimado (CA)</th>
                <th className="px-3 py-2 text-right font-semibold">A / E</th>
                <th className="px-3 py-2 text-right font-semibold">Relatividade</th>
                <th className="px-3 py-2 text-right font-semibold">IC 95%</th>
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
                  <td className="px-3 py-2 text-right text-slate-600">{pt.n_obs.toLocaleString("pt-BR")}</td>
                  <td className="px-3 py-2 text-right text-slate-700">{pt.exposure.toLocaleString("pt-BR", { maximumFractionDigits: 1 })}</td>
                  <td className="px-3 py-2 text-right text-slate-600">{pt.exposure_pct.toFixed(1)}%</td>
                  <td className="px-3 py-2 text-right font-medium text-red-700">{pt.observed.toFixed(5)}</td>
                  <td className="px-3 py-2 text-right font-medium text-blue-700">{pt.fitted_avg.toFixed(5)}</td>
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
        ) : (
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="px-3 py-2 text-left font-semibold">Variável</th>
                <th className="px-3 py-2 text-left font-semibold">Nível / Tipo</th>
                <th className="px-3 py-2 text-right font-semibold">β (Escala Original)</th>
                <th className="px-3 py-2 text-right font-semibold">SE</th>
                <th className="px-3 py-2 text-center font-semibold">SE %</th>
                <th className="px-3 py-2 text-right font-semibold">p-valor</th>
                <th className="px-3 py-2 text-right font-semibold">Relatividade</th>
                <th className="px-3 py-2 text-right font-semibold">IC 95%</th>
                <th className="px-3 py-2 text-right font-semibold">% Exp</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {allParameters.map((row, idx) => (
                <tr
                  key={`${row.term}-${row.level}-${idx}`}
                  className={row.is_base ? "bg-emerald-50/40" : "hover:bg-slate-50"}
                >
                  <td className="px-3 py-2 font-semibold text-slate-900">{row.term}</td>
                  <td className="px-3 py-2 text-slate-700">
                    {row.level}
                    {row.scale_note && (
                      <span className="ml-1.5 text-[10px] text-slate-400">({row.scale_note})</span>
                    )}
                  </td>
                  <td className="px-3 py-2 text-right font-mono text-slate-800">{row.beta.toFixed(5)}</td>
                  <td className="px-3 py-2 text-right font-mono text-slate-600">
                    {row.se !== null ? row.se.toFixed(5) : "—"}
                  </td>
                  <td className="px-3 py-2 text-center">
                    <SePctBadge sePct={row.se_pct} isBase={row.is_base} />
                  </td>
                  <td className="px-3 py-2 text-right text-slate-600">
                    {row.p_value !== null ? (row.p_value < 0.0001 ? "<0.0001" : row.p_value.toFixed(4)) : "—"}
                  </td>
                  <td className="px-3 py-2 text-right font-semibold text-emerald-800">
                    {row.relativity !== null ? row.relativity.toFixed(4) : "—"}
                  </td>
                  <td className="px-3 py-2 text-right text-slate-500">
                    {row.ci_low !== null && row.ci_high !== null
                      ? `[${row.ci_low.toFixed(3)}, ${row.ci_high.toFixed(3)}]`
                      : "—"}
                  </td>
                  <td className="px-3 py-2 text-right text-slate-600">{row.exposure_pct.toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
