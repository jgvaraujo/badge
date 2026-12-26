import {
  ArrowDown,
  ArrowUp,
  ChevronDown,
  ChevronRight,
  GripVertical,
  Pencil,
  Plus,
  Settings,
} from "lucide-react";
import type { VariableModelingConfig } from "../types";
import { rootChecked, semanticLabel, transformSummary } from "../modelingDefaults";

interface VariableTermGroupProps {
  config: VariableModelingConfig;
  semanticType: string;
  expanded: boolean;
  selectedForOneWay: boolean;
  selectedVariantId?: string | null;
  disabled?: boolean;
  reorderMode?: boolean;
  selectedForReorder?: boolean;
  canMoveUp?: boolean;
  canMoveDown?: boolean;
  onToggleExpand: () => void;
  onToggleRoot: () => void;
  onToggleVariant: (variantId: string) => void;
  onClickName: () => void;
  onClickVariant?: (variantId: string) => void;
  onOpenSettings: () => void;
  onEditVariant: (variantId: string) => void;
  onAddVariant: () => void;
  onSelectForReorder?: () => void;
  onMoveUp?: () => void;
  onMoveDown?: () => void;
  onDragStart?: (e: React.DragEvent) => void;
  onDragOver?: (e: React.DragEvent) => void;
  onDrop?: (e: React.DragEvent) => void;
  onDragEnd?: () => void;
  dragging?: boolean;
}

export function VariableTermGroup({
  config,
  semanticType,
  expanded,
  selectedForOneWay,
  selectedVariantId = null,
  disabled = false,
  reorderMode = false,
  selectedForReorder = false,
  canMoveUp = false,
  canMoveDown = false,
  onToggleExpand,
  onToggleRoot,
  onToggleVariant,
  onClickName,
  onClickVariant,
  onOpenSettings,
  onEditVariant,
  onAddVariant,
  onSelectForReorder,
  onMoveUp,
  onMoveDown,
  onDragStart,
  onDragOver,
  onDrop,
  onDragEnd,
  dragging = false,
}: VariableTermGroupProps) {
  const checked = rootChecked(config);
  const includedCount = config.variants.filter((v) => v.included).length;

  if (reorderMode) {
    return (
      <div
        draggable
        onDragStart={onDragStart}
        onDragOver={onDragOver}
        onDrop={onDrop}
        onDragEnd={onDragEnd}
        onClick={onSelectForReorder}
        className={`flex cursor-grab items-center gap-1 rounded-md bg-white px-1.5 py-1.5 text-xs active:cursor-grabbing ring-1 ${
          selectedForReorder
            ? "ring-indigo-400 bg-indigo-50/60"
            : "ring-slate-200/80"
        } ${dragging ? "opacity-50" : ""}`}
      >
        <span
          className="shrink-0 touch-none text-slate-400"
          title="Arraste para reposicionar"
          aria-hidden
        >
          <GripVertical className="h-4 w-4" />
        </span>
        <span className="min-w-0 flex-1 truncate font-medium text-slate-800">
          {config.column}
        </span>
        <span className="shrink-0 text-[10px] text-slate-400">
          {semanticLabel(semanticType)}
        </span>
        <button
          type="button"
          disabled={!canMoveUp}
          onClick={(e) => {
            e.stopPropagation();
            onMoveUp?.();
          }}
          className="rounded p-0.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800 disabled:opacity-30"
          title="Mover para cima"
        >
          <ArrowUp className="h-3.5 w-3.5" />
        </button>
        <button
          type="button"
          disabled={!canMoveDown}
          onClick={(e) => {
            e.stopPropagation();
            onMoveDown?.();
          }}
          className="rounded p-0.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800 disabled:opacity-30"
          title="Mover para baixo"
        >
          <ArrowDown className="h-3.5 w-3.5" />
        </button>
      </div>
    );
  }

  return (
    <div
      className={`rounded-md text-xs ring-1 ${
        selectedForOneWay && !selectedVariantId
          ? "bg-indigo-50/40 ring-indigo-300"
          : checked
            ? "bg-indigo-50/30 ring-indigo-200"
            : disabled
              ? "bg-slate-50 ring-slate-200"
              : "bg-white ring-slate-200/80"
      }`}
    >
      <div className="flex items-center gap-1 px-2 py-1.5">
        <button
          type="button"
          onClick={onToggleExpand}
          className="shrink-0 rounded p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          aria-label={expanded ? "Recolher" : "Expandir"}
        >
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" />
          )}
        </button>

        <input
          type="checkbox"
          checked={checked}
          onChange={onToggleRoot}
          disabled={disabled}
          className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500 disabled:cursor-default"
          title={disabled ? (checked ? "Incluída no modelo" : "Fora do modelo") : "Incluir variável no modelo"}
        />

        <button
          type="button"
          onClick={onClickName}
          className="min-w-0 flex-1 truncate text-left font-medium text-slate-800 hover:text-indigo-700 hover:underline"
          title="Abrir no One-Way"
        >
          {config.column}
        </button>

        <span className="shrink-0 text-[10px] text-slate-400" title="Tipo no Data Studio">
          {semanticLabel(semanticType)}
        </span>

        {checked && (
          <span className="shrink-0 rounded bg-slate-100 px-1.5 py-0.5 text-[10px] text-slate-600">
            {includedCount}/{config.variants.length}
          </span>
        )}

        <button
          type="button"
          onClick={onOpenSettings}
          disabled={disabled}
          className="shrink-0 rounded p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700 disabled:opacity-40"
          title="Configurações da variável"
        >
          <Settings className="h-3.5 w-3.5" />
        </button>
      </div>

      {expanded && (
        <div className="space-y-1 border-t border-slate-100 px-2 py-1.5 pl-8">
          {config.variants.map((v) => (
            <div
              key={v.id}
              className={`flex items-center gap-2 rounded px-1 py-0.5 ${
                selectedVariantId === v.id ? "bg-indigo-50 ring-1 ring-indigo-200" : ""
              }`}
            >
              <input
                type="checkbox"
                checked={v.included && config.enabled}
                disabled={disabled || !config.enabled}
                onChange={() => onToggleVariant(v.id)}
                className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500 disabled:opacity-40"
              />
              <button
                type="button"
                onClick={() => onClickVariant?.(v.id)}
                className="min-w-0 flex-1 truncate text-left text-slate-700 hover:text-indigo-700 hover:underline"
                title="Abrir One-Way desta variante"
              >
                {v.label}
                <span className="ml-1 text-[10px] text-slate-400">
                  ({transformSummary(v)})
                </span>
              </button>
              <button
                type="button"
                onClick={() => onEditVariant(v.id)}
                disabled={disabled}
                className="rounded p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700 disabled:opacity-40"
                title="Editar variante"
              >
                <Pencil className="h-3 w-3" />
              </button>
            </div>
          ))}
          {!disabled && (
            <button
              type="button"
              onClick={onAddVariant}
              className="flex items-center gap-1 py-0.5 text-[11px] font-medium text-indigo-600 hover:underline"
            >
              <Plus className="h-3 w-3" />
              Nova variante…
            </button>
          )}
        </div>
      )}
    </div>
  );
}
