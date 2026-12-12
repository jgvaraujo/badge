import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronLeft, ChevronRight, Search } from "lucide-react";

export type VariableFilter = "all" | "modeled" | "candidates";

export interface VariableOption {
  name: string;
  inModel: boolean;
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
    <div className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-1.5 shadow-xs">
      <span className="text-[11px] font-semibold text-slate-500">One-Way</span>

      <div className="inline-flex rounded-md bg-slate-100 p-0.5 text-[10px] font-semibold">
        {(
          [
            ["all", "Todas"],
            ["modeled", "Modelo"],
            ["candidates", "Candidatas"],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setFilter(key)}
            className={`rounded px-1.5 py-0.5 transition ${
              filter === key ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      <div ref={rootRef} className="relative w-[220px]">
        <div
          className={`flex h-7 items-center gap-1.5 rounded-md border bg-white px-2 ${
            open ? "border-indigo-500 ring-1 ring-indigo-200" : "border-slate-300"
          }`}
        >
          <Search className="h-3 w-3 shrink-0 text-slate-400" />
          {!open && selectedOpt && (
            <span
              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                selectedOpt.inModel ? "bg-emerald-500" : "bg-transparent ring-1 ring-slate-300"
              }`}
              title={selectedOpt.inModel ? "No modelo" : "Candidata"}
            />
          )}
          <input
            ref={inputRef}
            type="text"
            role="combobox"
            aria-expanded={open}
            aria-controls="variable-combobox-list"
            aria-autocomplete="list"
            value={open ? query : selected ?? ""}
            placeholder="Variável…"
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
            className="min-w-0 flex-1 bg-transparent text-[11px] text-slate-800 outline-none"
          />
          <button
            type="button"
            tabIndex={-1}
            onClick={() => {
              setOpen((v) => !v);
              if (!open) setQuery("");
            }}
            className="rounded p-0.5 text-slate-400 hover:bg-slate-100"
            aria-label="Abrir lista"
          >
            <ChevronDown className={`h-3 w-3 transition ${open ? "rotate-180" : ""}`} />
          </button>
        </div>

        {open && (
          <ul
            id="variable-combobox-list"
            role="listbox"
            className="absolute z-40 mt-1 max-h-56 w-full overflow-auto rounded-md border border-slate-200 bg-white py-0.5 shadow-lg"
          >
            {filtered.length === 0 ? (
              <li className="px-2.5 py-1.5 text-[11px] text-slate-400">Nenhuma</li>
            ) : (
              filtered.map((v) => {
                const active = v.name === selected;
                return (
                  <li key={v.name} role="option" aria-selected={active}>
                    <button
                      type="button"
                      onMouseDown={(e) => e.preventDefault()}
                      onClick={() => pick(v.name)}
                      className={`flex w-full items-center gap-2 px-2.5 py-1 text-left text-[11px] transition ${
                        active ? "bg-indigo-50" : "hover:bg-slate-50"
                      } ${v.inModel ? "font-medium text-slate-900" : "font-normal text-slate-600"}`}
                    >
                      <span
                        className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                          v.inModel ? "bg-emerald-500" : "bg-transparent ring-1 ring-slate-300"
                        }`}
                        aria-hidden
                      />
                      {v.name}
                    </button>
                  </li>
                );
              })
            )}
          </ul>
        )}
      </div>

      <div className="flex items-center">
        <button
          type="button"
          onClick={() => go(-1)}
          disabled={filtered.length === 0}
          className="rounded-l-md border border-slate-200 bg-white p-1 text-slate-600 hover:bg-slate-50 disabled:opacity-40"
          title="Anterior"
        >
          <ChevronLeft className="h-3.5 w-3.5" />
        </button>
        <span className="border-y border-slate-200 bg-slate-50 px-1.5 py-1 text-[10px] tabular-nums text-slate-500">
          {selectedIndex >= 0 ? selectedIndex + 1 : "—"}/{filtered.length}
        </span>
        <button
          type="button"
          onClick={() => go(1)}
          disabled={filtered.length === 0}
          className="rounded-r-md border border-slate-200 bg-white p-1 text-slate-600 hover:bg-slate-50 disabled:opacity-40"
          title="Próxima"
        >
          <ChevronRight className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}
