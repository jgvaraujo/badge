import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronLeft, ChevronRight, Search } from "lucide-react";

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
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const rootRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return variables.filter((v) => {
      if (filter === "modeled" && !v.inModel) return false;
      if (filter === "candidates" && v.inModel) return false;
      if (q && !v.name.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [variables, filter, query]);

  const selectedOpt = variables.find((v) => v.name === selected) ?? null;
  const selectedIndex = filtered.findIndex((v) => v.name === selected);

  const go = (delta: number) => {
    if (filtered.length === 0) return;
    const next =
      selectedIndex < 0
        ? 0
        : (selectedIndex + delta + filtered.length) % filtered.length;
    onSelect(filtered[next].name);
  };

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
        setQuery("");
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        setQuery("");
      }
    };
    document.addEventListener("mousedown", onDoc);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDoc);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  useEffect(() => {
    if (open) {
      inputRef.current?.focus();
      inputRef.current?.select();
    }
  }, [open]);

  const pick = (name: string) => {
    onSelect(name);
    setOpen(false);
    setQuery("");
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-xs">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold text-slate-700">
          Variável One-Way
          <span className="ml-2 font-normal tabular-nums text-slate-400">
            {selectedIndex >= 0 ? selectedIndex + 1 : "—"} / {filtered.length}
            {filtered.length !== variables.length || query
              ? ` (${variables.length} total)`
              : ""}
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
        <div ref={rootRef} className="relative min-w-[240px] flex-1">
          <div
            className={`flex items-center gap-2 rounded-lg border bg-white px-2.5 py-1.5 ${
              open ? "border-indigo-500 ring-1 ring-indigo-200" : "border-slate-300"
            }`}
          >
            <Search className="h-3.5 w-3.5 shrink-0 text-slate-400" />
            <input
              ref={inputRef}
              type="text"
              role="combobox"
              aria-expanded={open}
              aria-controls="variable-combobox-list"
              aria-autocomplete="list"
              value={open ? query : selected ?? ""}
              placeholder="Buscar ou selecionar variável..."
              onFocus={() => {
                setOpen(true);
                setQuery("");
              }}
              onChange={(e) => {
                setQuery(e.target.value);
                setOpen(true);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && filtered.length > 0) {
                  e.preventDefault();
                  pick(filtered[0].name);
                }
                if (e.key === "ArrowDown" && filtered.length > 0) {
                  e.preventDefault();
                  const idx = Math.max(0, selectedIndex);
                  const next = filtered[Math.min(idx + 1, filtered.length - 1)];
                  if (next) onSelect(next.name);
                }
                if (e.key === "ArrowUp" && filtered.length > 0) {
                  e.preventDefault();
                  const idx = selectedIndex < 0 ? 0 : selectedIndex;
                  const next = filtered[Math.max(idx - 1, 0)];
                  if (next) onSelect(next.name);
                }
              }}
              className={`min-w-0 flex-1 bg-transparent text-xs outline-none ${
                !open && selectedOpt?.inModel
                  ? "font-semibold text-emerald-700"
                  : "text-slate-800"
              }`}
            />
            <button
              type="button"
              tabIndex={-1}
              onClick={() => {
                setOpen((v) => !v);
                if (!open) setQuery("");
              }}
              className="rounded p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
              aria-label="Abrir lista"
            >
              <ChevronDown className={`h-3.5 w-3.5 transition ${open ? "rotate-180" : ""}`} />
            </button>
          </div>

          {open && (
            <ul
              id="variable-combobox-list"
              role="listbox"
              className="absolute z-40 mt-1 max-h-64 w-full overflow-auto rounded-lg border border-slate-200 bg-white py-1 shadow-lg"
            >
              {filtered.length === 0 ? (
                <li className="px-3 py-2 text-xs text-slate-400">Nenhuma variável</li>
              ) : (
                filtered.map((v) => {
                  const active = v.name === selected;
                  return (
                    <li key={v.name} role="option" aria-selected={active}>
                      <button
                        type="button"
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() => pick(v.name)}
                        className={`flex w-full items-center px-3 py-1.5 text-left text-xs transition ${
                          active ? "bg-indigo-50" : "hover:bg-slate-50"
                        } ${
                          v.inModel
                            ? "font-semibold text-emerald-700"
                            : "font-normal text-slate-700"
                        }`}
                      >
                        {v.name}
                      </button>
                    </li>
                  );
                })
              )}
            </ul>
          )}
        </div>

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

        {selectedOpt && (
          <span
            className={`text-[11px] font-medium ${
              selectedOpt.inModel ? "text-emerald-700" : "text-slate-500"
            }`}
          >
            {selectedOpt.inModel ? "No modelo" : "Candidata"}
          </span>
        )}
      </div>
    </div>
  );
}
