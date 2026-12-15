import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { Bell, CheckCircle2, AlertTriangle, X, XCircle, Trash2 } from "lucide-react";

export type NotificationTone = "ok" | "warn" | "error" | "info";

export interface AppNotification {
  id: string;
  message: string;
  tone: NotificationTone;
  createdAt: string; // ISO
}

interface NotifyOptions {
  tone?: NotificationTone;
}

interface NotificationContextValue {
  notifications: AppNotification[];
  notify: (message: string, options?: NotifyOptions) => void;
  clearAll: () => void;
  remove: (id: string) => void;
  toastSeconds: number;
}

const NotificationContext = createContext<NotificationContextValue | null>(null);

function toneStyles(tone: NotificationTone): string {
  switch (tone) {
    case "ok":
      return "border-emerald-200 bg-emerald-50 text-emerald-900";
    case "warn":
      return "border-amber-200 bg-amber-50 text-amber-900";
    case "error":
      return "border-red-200 bg-red-50 text-red-900";
    default:
      return "border-slate-200 bg-white text-slate-800";
  }
}

function ToneIcon({ tone }: { tone: NotificationTone }) {
  if (tone === "ok") return <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />;
  if (tone === "warn") return <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />;
  if (tone === "error") return <XCircle className="h-4 w-4 shrink-0 text-red-600" />;
  return <Bell className="h-4 w-4 shrink-0 text-slate-500" />;
}

function formatWhen(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("pt-BR", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function NotificationProvider({
  children,
  toastSeconds = 5,
}: {
  children: ReactNode;
  toastSeconds?: number;
}) {
  const [notifications, setNotifications] = useState<AppNotification[]>([]);
  const [toastIds, setToastIds] = useState<string[]>([]);
  const timersRef = useRef<Map<string, ReturnType<typeof setTimeout>>>(new Map());
  const seconds = Math.max(1, Math.min(60, toastSeconds || 5));

  const removeToast = useCallback((id: string) => {
    setToastIds((prev) => prev.filter((x) => x !== id));
    const t = timersRef.current.get(id);
    if (t) {
      clearTimeout(t);
      timersRef.current.delete(id);
    }
  }, []);

  const remove = useCallback(
    (id: string) => {
      setNotifications((prev) => prev.filter((n) => n.id !== id));
      removeToast(id);
    },
    [removeToast]
  );

  const clearAll = useCallback(() => {
    setNotifications([]);
    setToastIds([]);
    for (const t of timersRef.current.values()) clearTimeout(t);
    timersRef.current.clear();
  }, []);

  const notify = useCallback(
    (message: string, options?: NotifyOptions) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      const item: AppNotification = {
        id,
        message,
        tone: options?.tone ?? "info",
        createdAt: new Date().toISOString(),
      };
      setNotifications((prev) => [item, ...prev].slice(0, 100));
      setToastIds((prev) => [id, ...prev].slice(0, 5));
      const timer = setTimeout(() => removeToast(id), seconds * 1000);
      timersRef.current.set(id, timer);
    },
    [removeToast, seconds]
  );

  useEffect(() => {
    return () => {
      for (const t of timersRef.current.values()) clearTimeout(t);
      timersRef.current.clear();
    };
  }, []);

  const value = useMemo(
    () => ({ notifications, notify, clearAll, remove, toastSeconds: seconds }),
    [notifications, notify, clearAll, remove, seconds]
  );

  const toasts = notifications.filter((n) => toastIds.includes(n.id));

  return (
    <NotificationContext.Provider value={value}>
      {children}
      {/* Temporary toast stack — top right, below header */}
      <div className="pointer-events-none fixed top-16 right-4 z-[60] flex w-[min(100vw-2rem,360px)] flex-col gap-2">
        {toasts.map((n) => (
          <div
            key={n.id}
            className={`pointer-events-auto flex items-start gap-2 rounded-xl border px-3 py-2.5 shadow-lg ${toneStyles(n.tone)}`}
            role="status"
          >
            <ToneIcon tone={n.tone} />
            <div className="min-w-0 flex-1">
              <p className="text-xs font-medium leading-snug">{n.message}</p>
              <p className="mt-0.5 text-[10px] opacity-70">{formatWhen(n.createdAt)}</p>
            </div>
            <button
              type="button"
              onClick={() => removeToast(n.id)}
              className="rounded p-0.5 opacity-60 hover:bg-black/5 hover:opacity-100"
              aria-label="Dispensar"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        ))}
      </div>
    </NotificationContext.Provider>
  );
}

export function useNotifications(): NotificationContextValue {
  const ctx = useContext(NotificationContext);
  if (!ctx) {
    throw new Error("useNotifications must be used within NotificationProvider");
  }
  return ctx;
}

/** Bell + history panel for the app header (top-right). */
export function NotificationCenterButton() {
  const { notifications, clearAll, remove } = useNotifications();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDoc);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDoc);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="relative inline-flex h-9 w-9 items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-700 shadow-xs transition hover:bg-slate-50"
        aria-label="Central de notificações"
        aria-expanded={open}
      >
        <Bell className="h-4 w-4" />
        {notifications.length > 0 && (
          <span className="absolute -top-1 -right-1 flex h-4 min-w-4 items-center justify-center rounded-full bg-indigo-600 px-1 text-[10px] font-bold text-white">
            {notifications.length > 99 ? "99+" : notifications.length}
          </span>
        )}
      </button>

      {open && (
        <div className="absolute top-full right-0 z-50 mt-2 flex max-h-[70vh] w-[min(100vw-2rem,380px)] flex-col overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xl">
          <div className="flex items-center justify-between gap-2 border-b border-slate-100 px-3 py-2.5">
            <div>
              <div className="text-xs font-bold text-slate-900">Notificações</div>
              <div className="text-[10px] text-slate-500">
                {notifications.length === 0
                  ? "Nenhuma mensagem"
                  : `${notifications.length} mensagem${notifications.length === 1 ? "" : "ns"}`}
              </div>
            </div>
            <button
              type="button"
              disabled={notifications.length === 0}
              onClick={clearAll}
              className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-semibold text-slate-600 transition hover:bg-slate-100 disabled:opacity-40"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Limpar tudo
            </button>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto">
            {notifications.length === 0 ? (
              <div className="px-4 py-10 text-center text-xs text-slate-400">
                As mensagens de validação e outros avisos aparecem aqui.
              </div>
            ) : (
              <ul className="divide-y divide-slate-100">
                {notifications.map((n) => (
                  <li key={n.id} className={`px-3 py-2.5 ${toneStyles(n.tone)} border-0`}>
                    <div className="flex items-start gap-2">
                      <ToneIcon tone={n.tone} />
                      <div className="min-w-0 flex-1">
                        <p className="text-xs font-medium leading-snug text-slate-800">{n.message}</p>
                        <p className="mt-1 text-[10px] tabular-nums text-slate-500">
                          {formatWhen(n.createdAt)}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => remove(n.id)}
                        className="rounded p-0.5 text-slate-400 hover:bg-black/5 hover:text-slate-700"
                        aria-label="Remover"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
