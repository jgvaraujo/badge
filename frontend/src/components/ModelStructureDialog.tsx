import { useEffect } from "react";
import { X } from "lucide-react";
import type { FamilyType, LinkType } from "../types";

interface ColumnOption {
  name: string;
}

interface ModelStructureDialogProps {
  modelName: string;
  family: FamilyType;
  link: LinkType;
  tweediePower: number;
  target: string;
  exposure: string;
  weight: string;
  standardizeNumeric: boolean;
  robustSe: boolean;
  alpha: number;
  showAdvanced: boolean;
  columns: ColumnOption[];
  onChange: (patch: Record<string, unknown>) => void;
  onClose: () => void;
}

export function ModelStructureDialog({
  modelName,
  family,
  link,
  tweediePower,
  target,
  exposure,
  weight,
  standardizeNumeric,
  robustSe,
  alpha,
  showAdvanced,
  columns,
  onChange,
  onClose,
}: ModelStructureDialogProps) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4">
      <div
        role="dialog"
        aria-modal="true"
        className="flex max-h-[90vh] w-full max-w-lg flex-col rounded-xl bg-white shadow-xl ring-1 ring-slate-200"
      >
        <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Estrutura do modelo</h2>
            <p className="text-[11px] text-slate-500">Nome, família, target, exposição e opções</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-3 overflow-y-auto px-4 py-4">
          <div>
            <label className="mb-1 block text-[11px] font-semibold text-slate-600">
              Nome do modelo
            </label>
            <input
              type="text"
              value={modelName}
              onChange={(e) => onChange({ modelName: e.target.value })}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
            />
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="mb-1 block text-[11px] font-semibold text-slate-600">Família</label>
              <select
                value={family}
                onChange={(e) => onChange({ family: e.target.value as FamilyType })}
                className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
              >
                <option value="poisson">Poisson (Frequência)</option>
                <option value="gamma">Gamma (Severidade)</option>
                <option value="tweedie">Tweedie (Prêmio Puro)</option>
                <option value="binomial">Binomial (Logístico)</option>
                <option value="gaussian">Gaussian (Normal)</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] font-semibold text-slate-600">Link</label>
              <select
                value={link}
                onChange={(e) => onChange({ link: e.target.value as LinkType })}
                className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
              >
                <option value="auto">Auto</option>
                <option value="log">Log</option>
                <option value="identity">Identity</option>
                <option value="logit">Logit</option>
              </select>
            </div>
          </div>

          {family === "tweedie" && (
            <div>
              <label className="mb-1 flex justify-between text-[11px] font-semibold text-slate-600">
                <span>Potência Tweedie (p)</span>
                <span className="tabular-nums text-indigo-700">{tweediePower.toFixed(2)}</span>
              </label>
              <input
                type="range"
                min={1.05}
                max={1.95}
                step={0.05}
                value={tweediePower}
                onChange={(e) => onChange({ tweediePower: Number(e.target.value) })}
                className="w-full accent-indigo-600"
              />
            </div>
          )}

          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="mb-1 block text-[11px] font-semibold text-slate-600">Target (Y)</label>
              <select
                value={target}
                onChange={(e) => onChange({ target: e.target.value })}
                className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
              >
                {columns.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                Exposição (Offset)
              </label>
              <select
                value={exposure}
                onChange={(e) => onChange({ exposure: e.target.value })}
                className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
              >
                <option value="">(Nenhuma)</option>
                {columns
                  .filter((c) => c.name !== target)
                  .map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name}
                    </option>
                  ))}
              </select>
            </div>
          </div>

          <button
            type="button"
            onClick={() => onChange({ showAdvanced: !showAdvanced })}
            className="text-[11px] font-medium text-slate-600 hover:text-slate-900"
          >
            {showAdvanced ? "▾" : "▸"} Opções avançadas
          </button>

          {showAdvanced && (
            <div className="space-y-2 rounded-lg bg-slate-50 p-2.5 text-xs">
              <label className="flex cursor-pointer items-center gap-2 text-slate-700">
                <input
                  type="checkbox"
                  checked={standardizeNumeric}
                  onChange={(e) => onChange({ standardizeNumeric: e.target.checked })}
                  className="rounded border-slate-300 text-indigo-600"
                />
                Padronizar contínuas internamente
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-slate-700">
                <input
                  type="checkbox"
                  checked={robustSe}
                  onChange={(e) => onChange({ robustSe: e.target.checked })}
                  className="rounded border-slate-300 text-indigo-600"
                />
                Erros padrão robustos
              </label>
              <div>
                <label className="mb-0.5 block text-[11px] text-slate-600">Peso (sample_weight)</label>
                <select
                  value={weight}
                  onChange={(e) => onChange({ weight: e.target.value })}
                  className="w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                >
                  <option value="">(Nenhum)</option>
                  {columns
                    .filter((c) => c.name !== target && c.name !== exposure)
                    .map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                      </option>
                    ))}
                </select>
              </div>
              <div>
                <label className="mb-0.5 block text-[11px] text-slate-600">
                  Regularização L2 (alpha)
                </label>
                <input
                  type="number"
                  min={0}
                  step={0.001}
                  value={alpha}
                  onChange={(e) => onChange({ alpha: Math.max(0, Number(e.target.value)) })}
                  className="w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs tabular-nums"
                />
              </div>
            </div>
          )}
        </div>

        <div className="flex justify-end border-t border-slate-100 px-4 py-3">
          <button
            type="button"
            onClick={onClose}
            className="rounded-md bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
          >
            Fechar
          </button>
        </div>
      </div>
    </div>
  );
}
