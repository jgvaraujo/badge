import { useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, Search } from "lucide-react";

export type VariableFilter = "all" | "modeled" | "candidates";

export interface VariableOption {
  name: string;
  inModel: boolean;
  /** "ok" | "borderline" | "insignificant" | null when unknown / unmodeled */
  significance?: "ok" | "borderline" | "insignificant" | null;
}

interface VariableSelectorProps {
  variables: VariableOption[];
  selected: string | null;
  onSelect: (name: string) => void;
}

export function VariableSelector({ variables, selected, onSelect }: VariableSelectorProps) {
  const [filter, setFilter] = useState<VariableFilter>("all");
  const [query, setQuery] = useState("");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return variables.filter((v) => {
      if (filter === "modeled" && !v.inModel) return false;
      if (filter === "candidates" && v.inModel) return false;
      if (q && !v.name.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [variables, filter, query]);

  const selectedIndex = filtered.findIndex((v) => v.name === selected);

  const go = (delta: number) => {
    if (filtered.length === 0) return;
    const next =
      selectedIndex < 0
        ? 0
        : (selectedIndex + delta + filtered.length) % filtered.length;
    onSelect(filtered[next].name);
  };

  const sigDot = (sig: VariableOption["significance"], inModel: boolean) => {
    if (!inModel) return "bg-slate-400";
    if (sig === "insignificant") return "bg-red-500";
    if (sig === "borderline") return "bg-amber-500";
    return "bg-emerald-500";
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-xs">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold text-slate-700">
          Variável One-Way
          <span className="ml-2 font-normal tabular-nums text-slate-400">
            {selectedIndex >= 0 ? selectedIndex + 1 : "—"} / {filtered.length}
            {filtered.length !== variables.length ? ` (${variables.length} total)` : ""}
          </span>
        </span>
        <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-[11px] font-semibold">
          {(
            [
              ["all", "Todas"],
              ["modeled", "No modelo"],
              ["candidates", "Candidatas"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setFilter(key)}
              className={`rounded-md px-2.5 py-1 transition ${
                filter === key ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <div className="relative min-w-[200px] flex-1">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Buscar variável..."
            className="w-full rounded-lg border border-slate-300 bg-white py-1.5 pr-3 pl-8 text-xs text-slate-800 focus:border-indigo-500 focus:outline-none"
          />
        </div>

        <select
          value={selected ?? ""}
          onChange={(e) => e.target.value && onSelect(e.target.value)}
          className="min-w-[180px] flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-800"
        >
          {filtered.length === 0 ? (
            <option value="">Nenhuma variável</option>
          ) : (
            filtered.map((v) => (
              <option key={v.name} value={v.name}>
                {v.inModel ? "● " : "○ "}
                {v.name}
              </option>
            ))
          )}
        </select>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => go(-1)}
            disabled={filtered.length === 0}
            className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-600 hover:bg-slate-50 disabled:opacity-40"
            title="Anterior"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => go(1)}
            disabled={filtered.length === 0}
            className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-600 hover:bg-slate-50 disabled:opacity-40"
            title="Próxima"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>

        {selected && (
          <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-2.5 py-1 text-[11px] font-medium text-slate-700">
            <span
              className={`h-1.5 w-1.5 rounded-full ${sigDot(
                variables.find((v) => v.name === selected)?.significance ?? null,
                Boolean(variables.find((v) => v.name === selected)?.inModel)
              )}`}
            />
            {variables.find((v) => v.name === selected)?.inModel ? "No modelo" : "Candidata"}
          </span>
        )}
      </div>
    </div>
  );
}
