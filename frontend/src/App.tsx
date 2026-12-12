import { useCallback, useEffect, useState } from "react";
import { BarChart3, Database, Layers } from "lucide-react";
import { api } from "./api";
import { DataStudio } from "./pages/DataStudio";
import { GLMStudio } from "./pages/GLMStudio";
import type { DatasetRecord } from "./types";

type ActiveModule = "data" | "modeling";

function readRouteModule(): ActiveModule {
  return window.location.pathname.startsWith("/modeling") ? "modeling" : "data";
}

export function App() {
  const [module, setModule] = useState<ActiveModule>(readRouteModule);
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [activeDatasetId, setActiveDatasetId] = useState<string | null>(null);

  const navigate = (next: ActiveModule) => {
    setModule(next);
    const targetPath = next === "modeling" ? "/modeling" : "/data";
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

  useEffect(() => {
    refreshDatasets().catch(() => {});
  }, [refreshDatasets]);

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Top Navigation Bar with Explicit 2-Module Split */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-4 px-5 py-3">
          {/* Brand */}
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

          {/* Explicit Two-Page Navigation */}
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
              <span className="hidden rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-500 sm:inline">
                Radar
              </span>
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
              <span className="hidden rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-500 sm:inline">
                Emblem
              </span>
            </button>
          </nav>

          {/* Active Dataset Quick Switcher */}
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

      {/* Active Workspace Page */}
      <main>
        {module === "data" ? (
          <DataStudio
            datasets={datasets}
            activeDatasetId={activeDatasetId}
            onSelectDataset={(id) => setActiveDatasetId(id)}
            onDatasetsChanged={refreshDatasets}
            onGoToModeling={() => navigate("modeling")}
          />
        ) : (
          <GLMStudio
            activeDatasetId={activeDatasetId}
            onGoToData={() => navigate("data")}
          />
        )}
      </main>
    </div>
  );
}

export default App;
