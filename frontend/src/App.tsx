import { useCallback, useEffect, useRef, useState } from "react";
import { BarChart3, Database, Layers, Menu, Settings2, X } from "lucide-react";
import { api } from "./api";
import {
  NotificationCenterButton,
  NotificationProvider,
} from "./components/NotificationCenter";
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
  notification_toast_seconds: 5,
  workspace_path: "",
};

function readRouteModule(): ActiveModule {
  const path = window.location.pathname;
  if (path.startsWith("/modeling")) return "modeling";
  if (path.startsWith("/settings")) return "settings";
  return "data";
}

const NAV_ITEMS: {
  id: ActiveModule;
  label: string;
  icon: typeof Database;
}[] = [
  { id: "data", label: "Data Studio", icon: Database },
  { id: "modeling", label: "GLM Studio", icon: BarChart3 },
  { id: "settings", label: "Configurações", icon: Settings2 },
];

export function App() {
  const [module, setModule] = useState<ActiveModule>(readRouteModule);
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [activeDatasetId, setActiveDatasetId] = useState<string | null>(null);
  const [settings, setSettings] = useState<AppSettings>(FALLBACK_SETTINGS);
  const [menuOpen, setMenuOpen] = useState(false);
  const [schemaEpoch, setSchemaEpoch] = useState(0);
  const menuRef = useRef<HTMLDivElement>(null);

  const navigate = (next: ActiveModule) => {
    setModule(next);
    setMenuOpen(false);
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

  useEffect(() => {
    if (!menuOpen) return;
    const onDoc = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    document.addEventListener("mousedown", onDoc);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDoc);
      document.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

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

  useEffect(() => {
    if (module !== "settings") {
      refreshSettings().catch(() => {});
    }
  }, [module, refreshSettings]);

  const activeNav = NAV_ITEMS.find((n) => n.id === module);

  return (
    <NotificationProvider toastSeconds={settings.notification_toast_seconds ?? 5}>
      <div className="min-h-screen bg-slate-50">
        <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-xs">
          <div className="mx-auto flex max-w-[1600px] items-center justify-between gap-4 px-5 py-3">
            <div className="flex items-center gap-3">
              <div ref={menuRef} className="relative">
                <button
                  type="button"
                  onClick={() => setMenuOpen((v) => !v)}
                  className="inline-flex h-9 w-9 items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-700 shadow-xs transition hover:bg-slate-50"
                  aria-label="Abrir menu"
                  aria-expanded={menuOpen}
                >
                  {menuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
                </button>
                {menuOpen && (
                  <div className="absolute top-full left-0 z-50 mt-2 w-56 overflow-hidden rounded-xl border border-slate-200 bg-white py-1 shadow-lg">
                    {NAV_ITEMS.map((item) => {
                      const Icon = item.icon;
                      const active = module === item.id;
                      return (
                        <button
                          key={item.id}
                          type="button"
                          onClick={() => navigate(item.id)}
                          className={`flex w-full items-center gap-2.5 px-3.5 py-2.5 text-left text-xs font-semibold transition ${
                            active
                              ? "bg-indigo-50 text-indigo-700"
                              : "text-slate-700 hover:bg-slate-50"
                          }`}
                        >
                          <Icon className="h-4 w-4 shrink-0" />
                          {item.label}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>

              <div className="flex items-center gap-3">
                <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-xs">
                  <Layers className="h-5 w-5" />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-base font-extrabold tracking-tight text-slate-900">
                      badge
                    </span>
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-slate-600">
                      MVP v0.1
                    </span>
                    {activeNav && (
                      <span className="hidden text-[11px] font-medium text-slate-400 sm:inline">
                        · {activeNav.label}
                      </span>
                    )}
                  </div>
                  <p className="text-[11px] text-slate-500">
                    Polars Data Studio &amp; glum Actuarial GLM Workbench
                  </p>
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <span className="hidden text-xs font-medium text-slate-500 sm:inline">
                Dataset ativo:
              </span>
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
              <NotificationCenterButton />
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
              onSchemaSaved={() => setSchemaEpoch((n) => n + 1)}
            />
          ) : module === "modeling" ? (
            <GLMStudio
              activeDatasetId={activeDatasetId}
              onGoToData={() => navigate("data")}
              settings={settings}
              schemaEpoch={schemaEpoch}
            />
          ) : (
            <SettingsPage />
          )}
        </main>
      </div>
    </NotificationProvider>
  );
}

export default App;
