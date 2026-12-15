import { useEffect, useState } from "react";
import { X } from "lucide-react";
import type { ColumnModelingSettings, MissingPolicy, MissingStrategy, TermType } from "../types";
import { defaultMissingPolicy } from "../modelingDefaults";

interface VariableSettingsDialogProps {
  column: string;
  termType: TermType;
  nullPct: number | null;
  settings: ColumnModelingSettings;
  onSave: (settings: ColumnModelingSettings) => void;
  onClose: () => void;
}

export function VariableSettingsDialog({
  column,
  termType,
  nullPct,
  settings,
  onSave,
  onClose,
}: VariableSettingsDialogProps) {
  const isFactor = termType === "categorical" || termType === "ordinal";
  const [missing, setMissing] = useState<MissingPolicy>(
    settings.missing ?? defaultMissingPolicy(termType)
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const strategies: { value: MissingStrategy; label: string }[] = isFactor
    ? [
        { value: "level", label: "Nível dedicado" },
        { value: "impute_constant", label: "Constante (texto)" },
        { value: "error", label: "Bloquear se houver nulos" },
      ]
    : [
        { value: "impute_median", label: "Imputar mediana" },
        { value: "impute_mean", label: "Imputar média" },
        { value: "impute_constant", label: "Imputar constante" },
        { value: "error", label: "Bloquear se houver nulos" },
      ];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4">
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="var-settings-title"
        className="w-full max-w-md rounded-xl bg-white shadow-xl ring-1 ring-slate-200"
      >
        <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3">
          <div>
            <h2 id="var-settings-title" className="text-sm font-semibold text-slate-900">
              Configurações — {column}
            </h2>
            <p className="text-[11px] text-slate-500">
              Missings e ações gerais desta variável no modelo
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 px-4 py-4">
          <div className="rounded-lg bg-slate-50 px-3 py-2 text-[11px] text-slate-600">
            Missings no dataset:{" "}
            <span className="font-semibold text-slate-800">
              {nullPct == null ? "—" : `${nullPct.toFixed(1)}%`}
            </span>
          </div>

          <div>
            <label className="mb-1 block text-[11px] font-semibold text-slate-600">
              Tratamento de missing
            </label>
            <select
              value={missing.strategy}
              onChange={(e) =>
                setMissing((prev) => ({
                  ...prev,
                  strategy: e.target.value as MissingStrategy,
                }))
              }
              className="w-full rounded-md border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-800"
            >
              {strategies.map((s) => (
                <option key={s.value} value={s.value}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>

          {isFactor && missing.strategy === "level" && (
            <div>
              <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                Nome do nível missing
              </label>
              <input
                type="text"
                value={missing.missing_level ?? "(Missing)"}
                onChange={(e) =>
                  setMissing((prev) => ({ ...prev, missing_level: e.target.value }))
                }
                className="w-full rounded-md border border-slate-200 px-2 py-1.5 text-xs"
              />
            </div>
          )}

          {missing.strategy === "impute_constant" && (
            <div>
              <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                Valor constante
              </label>
              <input
                type={isFactor ? "text" : "number"}
                value={missing.fill_value ?? ""}
                onChange={(e) =>
                  setMissing((prev) => ({
                    ...prev,
                    fill_value: isFactor
                      ? e.target.value
                      : e.target.value === ""
                        ? null
                        : Number(e.target.value),
                  }))
                }
                className="w-full rounded-md border border-slate-200 px-2 py-1.5 text-xs"
              />
            </div>
          )}
        </div>

        <div className="flex justify-end gap-2 border-t border-slate-100 px-4 py-3">
          <button
            type="button"
            onClick={onClose}
            className="rounded-md px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
          >
            Cancelar
          </button>
          <button
            type="button"
            onClick={() => onSave({ column, missing })}
            className="rounded-md bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
          >
            Salvar
          </button>
        </div>
      </div>
    </div>
  );
}
