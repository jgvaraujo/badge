import { useMemo, useState } from "react";
import { RotateCcw, SlidersHorizontal, Table2 } from "lucide-react";
import { PlotlyChart } from "./PlotlyChart";
import type { BandingStrategy, DisplayBandingSpec, OneWayDiagnosticResponse } from "../types";

type ScaleMode = "response" | "relativity" | "linear_predictor" | "link";

/** Map a response-scale mean onto the canonical domain of the GLM link. */
function toLinkDomain(value: number | null | undefined, link: string | null): number | null {
  if (value === null || value === undefined || !Number.isFinite(value)) return null;
  if (link === "log") {
    // Exponential / Poisson / Gamma / Tweedie: g(μ) = log(μ). Non-positive means are undefined.
    return value > 0 ? Math.log(value) : null;
  }
  if (link === "logit") {
    // Binomial: g(μ) = log(μ / (1-μ)). Band rates of 0 or 1 are undefined.
    if (value <= 0 || value >= 1) return null;
    return Math.log(value / (1 - value));
  }
  // Identity (Gaussian) and unknown links leave μ unchanged.
  return value;
}

function linkScaleTitle(link: string | null): string {
  if (link === "log") return "Escala do Link · log(μ)";
  if (link === "logit") return "Escala do Link · logit(μ)";
  return "Escala do Link · μ";
}

interface OneWayChartProps {
  diagnostic: OneWayDiagnosticResponse;
  loading?: boolean;
  onBandingChange?: (banding: DisplayBandingSpec) => void;
  onBandingReset?: () => void;
  confidenceLevel?: number;
  /** Initial visibility of the tabular One-Way view under the chart. */
  showTableInitially?: boolean;
}

function ToggleBtn({
  active,
  onClick,
  colorClass,
  children,
  disabled,
}: {
  active: boolean;
  onClick: () => void;
  colorClass: string;
  children: React.ReactNode;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition disabled:opacity-40 ${
        active
          ? `${colorClass} text-white shadow-xs`
          : "bg-white text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50"
      }`}
    >
      {children}
    </button>
  );
}

export function OneWayChart({
  diagnostic,
  loading = false,
  onBandingChange,
  onBandingReset,
  confidenceLevel = 0.95,
  showTableInitially = false,
}: OneWayChartProps) {
  const [scale, setScale] = useState<ScaleMode>("response");
  const [showObserved, setShowObserved] = useState(true);
  const [showFitted, setShowFitted] = useState(true);
  const [showEffect, setShowEffect] = useState(true);
  const [showSe, setShowSe] = useState(true);
  const [showExposure, setShowExposure] = useState(true);
  const [showTable, setShowTable] = useState(showTableInitially);

  const [strategy, setStrategy] = useState<BandingStrategy>(
    diagnostic.display_banding?.strategy ?? "exposure_quantile"
  );
  const [nBins, setNBins] = useState<number>(diagnostic.display_banding?.n_bins ?? 10);
  const [customCutsText, setCustomCutsText] = useState<string>(
    diagnostic.display_banding?.custom_cuts?.join(", ") ?? ""
  );

  const currentVarKey = `${diagnostic.model_id}:${diagnostic.variable}:${diagnostic.display_banding?.strategy ?? ""}:${diagnostic.display_banding?.n_bins ?? ""}:${diagnostic.display_banding?.custom_cuts?.join(",") ?? ""}`;
  const [lastKey, setLastKey] = useState(currentVarKey);
  if (lastKey !== currentVarKey) {
    setLastKey(currentVarKey);
    setStrategy(diagnostic.display_banding?.strategy ?? "exposure_quantile");
    setNBins(diagnostic.display_banding?.n_bins ?? 10);
    setCustomCutsText(diagnostic.display_banding?.custom_cuts?.join(", ") ?? "");
    if (!diagnostic.is_modeled && scale === "linear_predictor") {
      setScale("response");
    }
    if (!diagnostic.link && scale === "link") {
      setScale("response");
    }
  }

  const applyBanding = (nextStrategy: BandingStrategy, nextBins: number, nextCutsText: string) => {
    if (!onBandingChange) return;
    let custom_cuts: number[] | null = null;
    if (nextStrategy === "custom") {
      const parsed = nextCutsText
        .split(/[,;\s]+/)
        .map((s) => Number(s.trim()))
        .filter((n) => Number.isFinite(n));
      if (parsed.length > 0) custom_cuts = parsed;
    }
    onBandingChange({ strategy: nextStrategy, n_bins: nextBins, custom_cuts });
  };

  const { traces, layout } = useMemo(() => {
    const pts = diagnostic.points;
    const x = pts.map((p) => p.label);
    const dataTraces: Record<string, unknown>[] = [];
    const showBand = showSe && showEffect;
    const toY = (value: number | null | undefined): number | null =>
      scale === "link" ? toLinkDomain(value, diagnostic.link) : (value ?? null);

    if (showExposure) {
      dataTraces.push({
        type: "bar",
        name: "Exposição",
        x,
        y: pts.map((p) => p.exposure),
        yaxis: "y2",
        marker: {
          color: pts.map((p) =>
            p.is_base ? "rgba(16, 185, 129, 0.24)" : "rgba(148, 163, 184, 0.30)"
          ),
        },
        customdata: pts.map((p) => [p.exposure_pct, p.n_obs]),
        hovertemplate:
          "Exposição: %{y:,.1f} (%{customdata[0]:.1f}% · %{customdata[1]:,} obs)<extra></extra>",
      });
    }

    if (scale === "response" || scale === "link") {
      if (showBand && diagnostic.is_modeled && pts.some((p) => p.model_base_high !== null)) {
        dataTraces.push({
          type: "scatter",
          mode: "lines",
          name: "IC (Base)",
          x,
          y: pts.map((p) => toY(p.model_base_high)),
          line: { width: 0 },
          showlegend: false,
          hoverinfo: "skip",
        });
        dataTraces.push({
          type: "scatter",
          mode: "lines",
          name: "Desvio Padrão (±SE)",
          x,
          y: pts.map((p) => toY(p.model_base_low)),
          fill: "tonexty",
          fillcolor: "rgba(16, 185, 129, 0.16)",
          line: { width: 0 },
          hoverinfo: "skip",
        });
      }
      if (showEffect && diagnostic.is_modeled) {
        dataTraces.push({
          type: "scatter",
          mode: "lines+markers",
          name: "Efeito na Base",
          x,
          y: pts.map((p) => toY(p.model_base)),
          line: { color: "#059669", width: 2.4 },
          marker: { size: 7, symbol: "diamond", color: "#059669" },
          hovertemplate: "Efeito Base: %{y:.5f}<extra></extra>",
        });
      }
      // Fitted avg is available for every band (modeled or not / intercept-only).
      if (showFitted) {
        dataTraces.push({
          type: "scatter",
          mode: "lines+markers",
          name: "Estimado Médio",
          x,
          y: pts.map((p) => toY(p.fitted_avg)),
          line: { color: "#2563eb", width: 2.5, dash: "dash" },
          marker: { size: 7, symbol: "square", color: "#2563eb" },
          hovertemplate: "Estimado Médio: %{y:.5f}<extra></extra>",
        });
      }
      if (showObserved) {
        dataTraces.push({
          type: "scatter",
          mode: "lines+markers",
          name: "Observado",
          x,
          y: pts.map((p) => toY(p.observed)),
          line: { color: "#dc2626", width: 2.6 },
          marker: { size: 8, symbol: "circle", color: "#dc2626" },
          customdata: pts.map((p) => p.actual_to_expected),
          hovertemplate: "Observado: %{y:.5f} (A/E: %{customdata:.3f})<extra></extra>",
        });
      }
    } else if (scale === "relativity") {
      if (showBand && diagnostic.is_modeled && pts.some((p) => p.rel_ci_high !== null)) {
        dataTraces.push({
          type: "scatter",
          mode: "lines",
          x,
          y: pts.map((p) => p.rel_ci_high),
          line: { width: 0 },
          showlegend: false,
          hoverinfo: "skip",
        });
        dataTraces.push({
          type: "scatter",
          mode: "lines",
          name: "Desvio Padrão (±SE)",
          x,
          y: pts.map((p) => p.rel_ci_low),
          fill: "tonexty",
          fillcolor: "rgba(16, 185, 129, 0.18)",
          line: { width: 0 },
          hoverinfo: "skip",
        });
      }
      if (showEffect && diagnostic.is_modeled) {
        dataTraces.push({
          type: "scatter",
          mode: "lines+markers",
          name: diagnostic.is_multiplicative ? "Relatividade exp(β)" : "Efeito β",
          x,
          y: pts.map((p) => p.relativity),
          line: { color: "#059669", width: 2.8 },
          marker: { size: 8, symbol: "diamond", color: "#059669" },
          hovertemplate: "Relatividade: %{y:.4f}<extra></extra>",
        });
      }
      if (showFitted) {
        dataTraces.push({
          type: "scatter",
          mode: "lines+markers",
          name: "Estimado Reescalado",
          x,
          y: pts.map((p) => p.fitted_rel),
          line: { color: "#2563eb", width: 2, dash: "dash" },
          marker: { size: 6, symbol: "square", color: "#2563eb" },
          hovertemplate: "Estimado Reescalado: %{y:.4f}<extra></extra>",
        });
      }
      if (showObserved) {
        dataTraces.push({
          type: "scatter",
          mode: "lines+markers",
          name: "Observado Reescalado",
          x,
          y: pts.map((p) => p.observed_rel),
          line: { color: "#dc2626", width: 2, dash: "dot" },
          marker: { size: 6, symbol: "circle", color: "#dc2626" },
          hovertemplate: "Observado Reescalado: %{y:.4f}<extra></extra>",
        });
      }
    } else {
      if (showSe && diagnostic.is_modeled && pts.some((p) => p.lp_high !== null)) {
        dataTraces.push({
          type: "scatter",
          mode: "lines",
          x,
          y: pts.map((p) => p.lp_high),
          line: { width: 0 },
          showlegend: false,
          hoverinfo: "skip",
        });
        dataTraces.push({
          type: "scatter",
          mode: "lines",
          name: "Desvio Padrão (±SE)",
          x,
          y: pts.map((p) => p.lp_low),
          fill: "tonexty",
          fillcolor: "rgba(16, 185, 129, 0.18)",
          line: { width: 0 },
          hoverinfo: "skip",
        });
      }
      dataTraces.push({
        type: "scatter",
        mode: "lines+markers",
        name: "Preditor Linear (β)",
        x,
        y: pts.map((p) => p.beta),
        line: { color: "#059669", width: 2.8 },
        marker: { size: 8, symbol: "diamond", color: "#059669" },
        customdata: pts.map((p) => p.se),
        hovertemplate: "β: %{y:.5f} (SE: %{customdata:.5f})<extra></extra>",
      });
    }

    const yTitle =
      scale === "response"
        ? "Média (Escala da Resposta)"
        : scale === "link"
          ? linkScaleTitle(diagnostic.link)
          : scale === "relativity"
            ? diagnostic.is_multiplicative
              ? "Relatividade exp(β) · Base = 1.0"
              : "Efeito Relativo"
            : "Preditor Linear (β)";

    const shapes: Record<string, unknown>[] = [];
    if (scale === "relativity") {
      shapes.push({
        type: "line",
        xref: "paper",
        x0: 0,
        x1: 1,
        yref: "y",
        y0: diagnostic.is_multiplicative ? 1.0 : 0.0,
        y1: diagnostic.is_multiplicative ? 1.0 : 0.0,
        line: { color: "#64748b", width: 1.2, dash: "dot" },
      });
    } else if (scale === "linear_predictor") {
      shapes.push({
        type: "line",
        xref: "paper",
        x0: 0,
        x1: 1,
        yref: "y",
        y0: 0.0,
        y1: 0.0,
        line: { color: "#64748b", width: 1.2, dash: "dot" },
      });
    }

    const maxExp = Math.max(...pts.map((p) => p.exposure), 1);
    return {
      traces: dataTraces,
      layout: {
        margin: { t: 24, r: 68, b: 68, l: 68 },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "#ffffff",
        hovermode: "x unified",
        legend: {
          orientation: "h",
          yanchor: "bottom",
          y: 1.02,
          xanchor: "left",
          x: 0,
          font: { size: 12 },
        },
        xaxis: {
          title: {
            text: diagnostic.is_numeric
              ? `${diagnostic.variable} (faixas de exibição na escala original)`
              : diagnostic.variable,
            font: { size: 12, color: "#475569" },
          },
          tickangle: x.length > 7 ? -28 : 0,
          gridcolor: "#f1f5f9",
          linecolor: "#cbd5e1",
        },
        yaxis: {
          title: { text: yTitle, font: { size: 12, color: "#0f172a" } },
          gridcolor: "#e2e8f0",
          zeroline: false,
        },
        yaxis2: {
          title: { text: "Exposição", font: { size: 11, color: "#64748b" } },
          overlaying: "y",
          side: "right",
          showgrid: false,
          rangemode: "tozero",
          range: [0, maxExp * 2.25],
        },
        shapes,
        bargap: 0.25,
      } as Record<string, unknown>,
    };
  }, [diagnostic, scale, showObserved, showFitted, showEffect, showSe, showExposure]);

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="text-base font-semibold text-slate-900">{diagnostic.variable}</h3>
          {diagnostic.is_modeled ? (
            <span className="inline-flex items-center rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 ring-1 ring-emerald-200">
              No modelo ({diagnostic.term_type})
            </span>
          ) : (
            <span className="inline-flex items-center rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600 ring-1 ring-slate-200">
              Fora do modelo · média do fit
            </span>
          )}
          {diagnostic.base_level && (
            <span className="text-xs text-slate-500">
              Base: <strong className="text-slate-700">{diagnostic.base_level}</strong>
            </span>
          )}
          {diagnostic.ref_value !== null && (
            <span className="text-xs text-slate-500">
              Ref. original:{" "}
              <strong className="tabular-nums text-slate-700">
                {diagnostic.ref_value.toLocaleString("pt-BR")}
              </strong>
            </span>
          )}
        </div>

        <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-xs font-medium">
          {(
            [
              ["response", "Obs vs Est"],
              ["relativity", "Relatividade"],
              ["linear_predictor", "Preditor Linear (β)"],
              ["link", "Escala do Link"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              disabled={
                (key === "linear_predictor" && !diagnostic.is_modeled) ||
                (key === "link" && !diagnostic.link)
              }
              onClick={() => setScale(key)}
              className={`rounded-md px-2.5 py-1 transition disabled:opacity-40 ${
                scale === key
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 bg-slate-50/70 px-4 py-2 text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          {scale !== "linear_predictor" && (
            <>
              <ToggleBtn
                active={showObserved}
                onClick={() => setShowObserved((v) => !v)}
                colorClass="bg-red-600"
              >
                Observado
              </ToggleBtn>
              <ToggleBtn
                active={showFitted}
                onClick={() => setShowFitted((v) => !v)}
                colorClass="bg-blue-600"
              >
                Estimado
              </ToggleBtn>
            </>
          )}
          {diagnostic.is_modeled && (
            <ToggleBtn
              active={showEffect}
              onClick={() => setShowEffect((v) => !v)}
              colorClass="bg-emerald-600"
              disabled={scale === "linear_predictor"}
            >
              Efeito Base
            </ToggleBtn>
          )}
          {diagnostic.is_modeled && (
            <ToggleBtn
              active={showSe}
              onClick={() => setShowSe((v) => !v)}
              colorClass="bg-teal-700"
            >
              Desvio Padrão (±SE · {(confidenceLevel * 100).toFixed(0)}%)
            </ToggleBtn>
          )}
          <ToggleBtn
            active={showExposure}
            onClick={() => setShowExposure((v) => !v)}
            colorClass="bg-slate-600"
          >
            Exposição
          </ToggleBtn>
        </div>

        {diagnostic.is_numeric && onBandingChange && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1 font-medium text-slate-600">
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Faixas:
            </span>
            <select
              value={strategy}
              onChange={(e) => {
                const next = e.target.value as BandingStrategy;
                setStrategy(next);
                if (next !== "custom") applyBanding(next, nBins, customCutsText);
              }}
              className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs text-slate-800"
            >
              <option value="exposure_quantile">Quantis p/ Exposição</option>
              <option value="quantile">Quantis</option>
              <option value="equal_width">Largura Igual</option>
              <option value="exact">Valores Exatos</option>
              <option value="custom">Cortes Manuais</option>
            </select>
            {strategy !== "exact" && strategy !== "custom" && (
              <select
                value={nBins}
                onChange={(e) => {
                  const next = Number(e.target.value);
                  setNBins(next);
                  applyBanding(strategy, next, customCutsText);
                }}
                className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs text-slate-800"
              >
                {[5, 8, 10, 12, 15, 20, 25].map((n) => (
                  <option key={n} value={n}>
                    {n} faixas
                  </option>
                ))}
              </select>
            )}
            {strategy === "custom" && (
              <div className="flex items-center gap-1">
                <input
                  type="text"
                  value={customCutsText}
                  onChange={(e) => setCustomCutsText(e.target.value)}
                  placeholder="ex: 25, 35, 50, 65"
                  className="w-36 rounded-md border border-slate-300 bg-white px-2 py-1 text-xs text-slate-800"
                />
                <button
                  type="button"
                  onClick={() => applyBanding("custom", nBins, customCutsText)}
                  className="rounded-md bg-indigo-600 px-2 py-1 text-xs font-medium text-white hover:bg-indigo-700"
                >
                  Aplicar
                </button>
              </div>
            )}
            {onBandingReset && (
              <button
                type="button"
                onClick={onBandingReset}
                title="Restaurar faixas padrão desta variável"
                className="rounded-md p-1 text-slate-500 ring-1 ring-slate-200 hover:bg-white hover:text-slate-800"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        )}
      </div>

      <div className={`relative p-2 transition-opacity ${loading ? "opacity-50" : "opacity-100"}`}>
        <PlotlyChart data={traces} layout={layout} className="h-[430px] w-full" />
      </div>

      <div className="flex items-center justify-between gap-2 border-t border-slate-100 px-4 py-2">
        <button
          type="button"
          onClick={() => setShowTable((v) => !v)}
          className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[11px] font-semibold transition ${
            showTable
              ? "bg-indigo-600 text-white shadow-xs"
              : "bg-white text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50"
          }`}
        >
          <Table2 className="h-3.5 w-3.5" />
          Tabela One-Way {showTable ? "▾" : "▸"}
        </button>
        <span className="text-[11px] text-slate-400">
          {diagnostic.points.length} faixa{diagnostic.points.length === 1 ? "" : "s"}
        </span>
      </div>

      {showTable && (
        <div className="border-t border-slate-100">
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
    </div>
  );
}
