import { useMemo, useState } from "react";
import { SlidersHorizontal } from "lucide-react";
import { PlotlyChart } from "./PlotlyChart";
import type { BandingStrategy, DisplayBandingSpec, OneWayDiagnosticResponse } from "../types";

type ScaleMode = "response" | "relativity" | "linear_predictor";

interface EmblemChartProps {
  diagnostic: OneWayDiagnosticResponse;
  loading?: boolean;
  onBandingChange?: (banding: DisplayBandingSpec) => void;
}

export function EmblemChart({ diagnostic, loading = false, onBandingChange }: EmblemChartProps) {
  const [scale, setScale] = useState<ScaleMode>("response");
  const [showObserved, setShowObserved] = useState(true);
  const [showFitted, setShowFitted] = useState(true);
  const [showEffect, setShowEffect] = useState(true);
  const [showExposure, setShowExposure] = useState(true);

  const [strategy, setStrategy] = useState<BandingStrategy>(
    diagnostic.display_banding?.strategy ?? "exposure_quantile"
  );
  const [nBins, setNBins] = useState<number>(diagnostic.display_banding?.n_bins ?? 10);
  const [customCutsText, setCustomCutsText] = useState<string>(
    diagnostic.display_banding?.custom_cuts?.join(", ") ?? ""
  );

  // Sync banding inputs when switching variables
  const currentVarKey = `${diagnostic.model_id}:${diagnostic.variable}`;
  const [lastKey, setLastKey] = useState(currentVarKey);
  if (lastKey !== currentVarKey) {
    setLastKey(currentVarKey);
    setStrategy(diagnostic.display_banding?.strategy ?? "exposure_quantile");
    setNBins(diagnostic.display_banding?.n_bins ?? 10);
    setCustomCutsText(diagnostic.display_banding?.custom_cuts?.join(", ") ?? "");
    if (!diagnostic.is_modeled && scale === "linear_predictor") {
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
      if (parsed.length > 0) {
        custom_cuts = parsed;
      }
    }
    onBandingChange({
      strategy: nextStrategy,
      n_bins: nextBins,
      custom_cuts,
    });
  };

  const { traces, layout } = useMemo(() => {
    const pts = diagnostic.points;
    const x = pts.map((p) => p.label);
    const dataTraces: Record<string, unknown>[] = [];

    // 1. Exposure bars on secondary right Y-axis (drawn first so lines sit cleanly on top)
    if (showExposure) {
      dataTraces.push({
        type: "bar",
        name: "Exposição",
        x,
        y: pts.map((p) => p.exposure),
        yaxis: "y2",
        marker: {
          color: pts.map((p) => (p.is_base ? "rgba(16, 185, 129, 0.24)" : "rgba(148, 163, 184, 0.30)")),
          line: {
            color: pts.map((p) => (p.is_base ? "rgba(5, 150, 105, 0.55)" : "rgba(100, 116, 139, 0.35)")),
            width: 1,
          },
        },
        customdata: pts.map((p) => [p.exposure_pct, p.n_obs]),
        hovertemplate: "Exposição: %{y:,.1f} (%{customdata[0]:.1f}% · %{customdata[1]:,} obs)<extra></extra>",
      });
    }

    if (scale === "response") {
      // Confidence band around Model Prediction at Base (CM)
      if (showEffect && diagnostic.is_modeled && pts.some((p) => p.model_base_high !== null)) {
        dataTraces.push({
          type: "scatter",
          mode: "lines",
          name: "IC 95% (Base)",
          x,
          y: pts.map((p) => p.model_base_high),
          line: { width: 0 },
          showlegend: false,
          hoverinfo: "skip",
        });
        dataTraces.push({
          type: "scatter",
          mode: "lines",
          name: "IC 95% Efeito Base",
          x,
          y: pts.map((p) => p.model_base_low),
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
          name: "Efeito na Base (CM)",
          x,
          y: pts.map((p) => p.model_base),
          line: { color: "#059669", width: 2.4 },
          marker: { size: 7, symbol: "diamond", color: "#059669" },
          customdata: pts.map((p) => [p.model_base_low, p.model_base_high, p.relativity]),
          hovertemplate:
            "Efeito Base (CM): %{y:.5f}<br>Relatividade: %{customdata[2]:.4f}<extra></extra>",
        });
      }

      if (showFitted) {
        dataTraces.push({
          type: "scatter",
          mode: "lines+markers",
          name: "Estimado Médio (CA)",
          x,
          y: pts.map((p) => p.fitted_avg),
          line: { color: "#2563eb", width: 2.5, dash: "dash" },
          marker: { size: 7, symbol: "square", color: "#2563eb" },
          hovertemplate: "Estimado Médio (CA): %{y:.5f}<extra></extra>",
        });
      }

      if (showObserved) {
        dataTraces.push({
          type: "scatter",
          mode: "lines+markers",
          name: "Observado",
          x,
          y: pts.map((p) => p.observed),
          line: { color: "#dc2626", width: 2.6 },
          marker: { size: 8, symbol: "circle", color: "#dc2626" },
          customdata: pts.map((p) => p.actual_to_expected),
          hovertemplate: "Observado: %{y:.5f} (A/E: %{customdata:.3f})<extra></extra>",
        });
      }
    } else if (scale === "relativity") {
      if (showEffect && diagnostic.is_modeled && pts.some((p) => p.rel_ci_high !== null)) {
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
          name: "IC 95% Relatividade",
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
          customdata: pts.map((p) => [p.rel_ci_low, p.rel_ci_high]),
          hovertemplate:
            "Relatividade: %{y:.4f} (IC 95%: [%{customdata[0]:.4f}, %{customdata[1]:.4f}])<extra></extra>",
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
      // Linear predictor scale
      if (diagnostic.is_modeled && pts.some((p) => p.lp_high !== null)) {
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
          name: "IC 95% (β ± 1.96 SE)",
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

    const chartLayout: Record<string, unknown> = {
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
        // Keep exposure bars in the lower 45% of the plot so lines remain crystal clear
        range: [0, maxExp * 2.25],
      },
      shapes,
      bargap: 0.25,
    };

    return { traces: dataTraces, layout: chartLayout };
  }, [diagnostic, scale, showObserved, showFitted, showEffect, showExposure]);

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
      {/* Header & Scale Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="text-base font-semibold text-slate-900">{diagnostic.variable}</h3>
          {diagnostic.is_modeled ? (
            <span className="inline-flex items-center rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 ring-1 ring-emerald-200">
              No modelo ({diagnostic.term_type})
            </span>
          ) : (
            <span className="inline-flex items-center rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-700 ring-1 ring-amber-200">
              Candidata (fora do modelo)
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

        {/* Scale mode segmented toggle */}
        <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-xs font-medium">
          <button
            type="button"
            onClick={() => setScale("response")}
            className={`rounded-md px-2.5 py-1 transition ${
              scale === "response"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Obs vs Est
          </button>
          <button
            type="button"
            onClick={() => setScale("relativity")}
            className={`rounded-md px-2.5 py-1 transition ${
              scale === "relativity"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Relatividade
          </button>
          <button
            type="button"
            disabled={!diagnostic.is_modeled}
            onClick={() => setScale("linear_predictor")}
            className={`rounded-md px-2.5 py-1 transition disabled:opacity-40 ${
              scale === "linear_predictor"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Preditor Linear (β)
          </button>
        </div>
      </div>

      {/* Curve toggles & live display banding controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 bg-slate-50/70 px-4 py-2 text-xs">
        <div className="flex flex-wrap items-center gap-4">
          {scale !== "linear_predictor" && (
            <>
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-700">
                <input
                  type="checkbox"
                  checked={showObserved}
                  onChange={(e) => setShowObserved(e.target.checked)}
                  className="rounded border-slate-300 text-red-600 focus:ring-red-500"
                />
                <span className="h-2 w-2 rounded-full bg-red-600" />
                Observado
              </label>
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-700">
                <input
                  type="checkbox"
                  checked={showFitted}
                  onChange={(e) => setShowFitted(e.target.checked)}
                  className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                />
                <span className="h-2 w-2 rounded-full bg-blue-600" />
                Estimado (CA)
              </label>
            </>
          )}
          {diagnostic.is_modeled && (
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-700">
              <input
                type="checkbox"
                checked={showEffect}
                onChange={(e) => setShowEffect(e.target.checked)}
                className="rounded border-slate-300 text-emerald-600 focus:ring-emerald-500"
              />
              <span className="h-2 w-2 rounded-full bg-emerald-600" />
              Efeito Base (CM) ± 2 SE
            </label>
          )}
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-700">
            <input
              type="checkbox"
              checked={showExposure}
              onChange={(e) => setShowExposure(e.target.checked)}
              className="rounded border-slate-300 text-slate-600 focus:ring-slate-500"
            />
            <span className="h-2 w-2 rounded-xs bg-slate-400" />
            Exposição
          </label>
        </div>

        {/* Live display banding override for numeric variables */}
        {diagnostic.is_numeric && onBandingChange && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1 font-medium text-slate-600">
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Faixas (só exibição):
            </span>
            <select
              value={strategy}
              onChange={(e) => {
                const next = e.target.value as BandingStrategy;
                setStrategy(next);
                if (next !== "custom") {
                  applyBanding(next, nBins, customCutsText);
                }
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
          </div>
        )}
      </div>

      {/* Chart body */}
      <div className={`relative p-2 transition-opacity ${loading ? "opacity-50" : "opacity-100"}`}>
        <PlotlyChart data={traces} layout={layout} className="h-[430px] w-full" />
      </div>
    </div>
  );
}
