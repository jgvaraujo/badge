import { useEffect, useState } from "react";
import { X } from "lucide-react";

interface SaveModelDialogProps {
  defaultName: string;
  canOverwrite: boolean;
  overwriteLabel?: string | null;
  onClose: () => void;
  onSaveNew: (name: string) => void;
  onOverwrite: (name: string) => void;
}

export function SaveModelDialog({
  defaultName,
  canOverwrite,
  overwriteLabel,
  onClose,
  onSaveNew,
  onOverwrite,
}: SaveModelDialogProps) {
  const [name, setName] = useState(defaultName);
  const [mode, setMode] = useState<"new" | "overwrite">(canOverwrite ? "overwrite" : "new");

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
        className="w-full max-w-md rounded-xl bg-white shadow-xl ring-1 ring-slate-200"
      >
        <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3">
          <h2 className="text-sm font-semibold text-slate-900">Salvar modelo</h2>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="space-y-3 px-4 py-4">
          <div>
            <label className="mb-1 block text-[11px] font-semibold text-slate-600">Nome</label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full rounded-md border border-slate-200 px-2 py-1.5 text-xs"
            />
          </div>
          {canOverwrite && (
            <div className="space-y-1.5">
              <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-700">
                <input
                  type="radio"
                  checked={mode === "overwrite"}
                  onChange={() => setMode("overwrite")}
                  className="text-indigo-600"
                />
                Sobrescrever «{overwriteLabel ?? "modelo"}»
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-700">
                <input
                  type="radio"
                  checked={mode === "new"}
                  onChange={() => setMode("new")}
                  className="text-indigo-600"
                />
                Salvar como novo modelo
              </label>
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
            disabled={!name.trim()}
            onClick={() =>
              mode === "overwrite" && canOverwrite
                ? onOverwrite(name.trim())
                : onSaveNew(name.trim())
            }
            className="rounded-md bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            Confirmar
          </button>
        </div>
      </div>
    </div>
  );
}
