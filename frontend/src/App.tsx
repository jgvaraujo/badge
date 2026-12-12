import { useCallback, useEffect, useState } from "react";
import { BarChart3, Database, Layers, Settings2 } from "lucide-react";
import { api } from "./api";
import { DataStudio } from "./pages/DataStudio";
import { GLMStudio } from "./pages/GLMStudio";
import { SettingsPage } from "./pages/SettingsPage";
import type { AppSettings, DatasetRecord } from "./types";

type ActiveModule = "data" | "modeling" | "settings";

const FALLBACK_SETTINGS: AppSettings = {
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
  workspace_path: "",
};

function readRouteModule(): ActiveModule {
  const path = window.location.pathname;
  if (path.startsWith("/modeling")) return "modeling";
  if (path.startsWith("/settings")) return "settings";
  return "data";
}

export function App() {
  const [module, setModule] = useState<ActiveModule>(readRouteModule);
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [activeDatasetId, setActiveDatasetId] = useState<string | null>(null);
  const [settings, setSettings] = useState<AppSettings>(FALLBACK_SETTINGS);

  const navigate = (next: ActiveModule) => {
    setModule(next);
    const targetPath =
      next === "modeling" ? "/modeling" : next === "settings" ? "/settings" : "/data";
    if (window.location.pathname !== targetPath) {
      window.history.pushState({}, "", targetPath);
    }
  };

  useEffect(() => {
    const onPop = () => setModule(readRouteModule());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const refreshDatasets = useCallback(async (selectId?: string) => {
    const list = await api.listDatasets();
    setDatasets(list);
    if (selectId) {
      setActiveDatasetId(selectId);
    } else {
      setActiveDatasetId((prev) => {
        if (prev && list.some((d) => d.id === prev)) return prev;
        return list[0]?.id ?? null;
      });
    }
  }, []);

  const refreshSettings = useCallback(async () => {
    try {
      const s = await api.getSettings();
      setSettings(s);
    } catch {
      // keep fallback
    }
  }, []);

  useEffect(() => {
    refreshDatasets().catch(() => {});
    refreshSettings().catch(() => {});
  }, [refreshDatasets, refreshSettings]);

  // Reload settings when leaving Settings page so other modules pick up changes
  useEffect(() => {
    if (module !== "settings") {
      refreshSettings().catch(() => {});
    }
  }, [module, refreshSettings]);

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-4 px-5 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-xs">
              <Layers className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-base font-extrabold tracking-tight text-slate-900">badge</span>
                <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-slate-600">
                  MVP v0.1
                </span>
              </div>
              <p className="text-[11px] text-slate-500">
                Polars Data Studio &amp; glum Actuarial GLM Workbench
              </p>
            </div>
          </div>

          <nav className="inline-flex rounded-xl bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => navigate("data")}
              className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition ${
                module === "data"
                  ? "bg-white text-indigo-700 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Database className="h-4 w-4" />
              <span>Data Studio</span>
            </button>
            <button
              type="button"
              onClick={() => navigate("modeling")}
              className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition ${
                module === "modeling"
                  ? "bg-white text-indigo-700 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <BarChart3 className="h-4 w-4" />
              <span>GLM Studio</span>
            </button>
            <button
              type="button"
              onClick={() => navigate("settings")}
              className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition ${
                module === "settings"
                  ? "bg-white text-indigo-700 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Settings2 className="h-4 w-4" />
              <span>Configurações</span>
            </button>
          </nav>

          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-slate-500">Dataset ativo:</span>
            <select
              value={activeDatasetId ?? ""}
              onChange={(e) => setActiveDatasetId(e.target.value || null)}
              disabled={datasets.length === 0}
              className="max-w-[230px] rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-800 disabled:bg-slate-100 disabled:text-slate-400"
            >
              {datasets.length === 0 ? (
                <option value="">Nenhum dataset</option>
              ) : (
                datasets.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    {ds.name} ({ds.n_rows.toLocaleString("pt-BR")})
                  </option>
                ))
              )}
            </select>
          </div>
        </div>
      </header>

      <main>
        {module === "data" ? (
          <DataStudio
            datasets={datasets}
            activeDatasetId={activeDatasetId}
            onSelectDataset={(id) => setActiveDatasetId(id)}
            onDatasetsChanged={refreshDatasets}
            onGoToModeling={() => navigate("modeling")}
            sampleNRows={settings.sample_n_rows}
          />
        ) : module === "modeling" ? (
          <GLMStudio
            activeDatasetId={activeDatasetId}
            onGoToData={() => navigate("data")}
            settings={settings}
          />
        ) : (
          <SettingsPage />
        )}
      </main>
    </div>
  );
}

export default App;
