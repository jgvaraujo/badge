import { useEffect, useState } from "react";
import { Check, Save, Settings2 } from "lucide-react";
import { api } from "../api";
import type { AppSettings, BandingStrategy, FamilyType, LinkType, SignificanceCriterion } from "../types";

const DEFAULT_SETTINGS: AppSettings = {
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
};

export function SettingsPage() {
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getSettings()
      .then((s) => setSettings(s))
      .catch((err) => setError(err instanceof Error ? err.message : String(err)))
      .finally(() => setLoading(false));
  }, []);

  const patch = <K extends keyof AppSettings>(key: K, value: AppSettings[K]) => {
    setSettings((prev) => ({ ...prev, [key]: value }));
    setSaved(false);
  };

  const handleSave = async () => {
    setSaving(true);
    setError(null);
    try {
      const next = await api.updateSettings(settings);
      setSettings(next);
      setSaved(true);
      setTimeout(() => setSaved(false), 2500);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  if (loading) {
    return (
      <div className="mx-auto max-w-3xl p-8 text-sm text-slate-500">Carregando configurações...</div>
    );
  }

  return (
    <div className="mx-auto max-w-3xl space-y-5 p-5">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Settings2 className="h-5 w-5 text-indigo-600" />
          <div>
            <h1 className="text-lg font-bold text-slate-900">Configurações Gerais</h1>
            <p className="text-xs text-slate-500">
              Preferências persistidas no workspace local (workspace_settings.json).
            </p>
          </div>
        </div>
        <button
          type="button"
          disabled={saving}
          onClick={handleSave}
          className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition ${
            saved
              ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
              : "bg-indigo-600 text-white hover:bg-indigo-700"
          }`}
        >
          {saved ? <Check className="h-4 w-4" /> : <Save className="h-4 w-4" />}
          {saving ? "Salvando..." : saved ? "Salvo" : "Salvar"}
        </button>
      </div>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-700">
          {error}
        </div>
      )}

      {/* Significance */}
      <section className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <h2 className="text-sm font-bold text-slate-900">Significância (Tabela de Betas)</h2>
        <div className="grid gap-3 sm:grid-cols-2">
          <label className="text-xs">
            <span className="mb-1 block font-semibold text-slate-600">Critério</span>
            <select
              value={settings.significance_criterion}
              onChange={(e) => patch("significance_criterion", e.target.value as SignificanceCriterion)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5"
            >
              <option value="pvalue">p-valor</option>
              <option value="se_pct">SE%</option>
              <option value="combined">Combinado (p-valor OU SE%)</option>
            </select>
          </label>
          <label className="text-xs">
            <span className="mb-1 block font-semibold text-slate-600">
              Insignificante (vermelho) — p ≥
            </span>
            <input
              type="number"
              step={0.01}
              min={0}
              max={1}
              value={settings.p_insignificant}
              onChange={(e) => patch("p_insignificant", Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 tabular-nums"
            />
          </label>
          <label className="text-xs">
            <span className="mb-1 block font-semibold text-slate-600">
              Quase insignificante (âmbar) — p ≥
            </span>
            <input
              type="number"
              step={0.01}
              min={0}
              max={1}
              value={settings.p_borderline}
              onChange={(e) => patch("p_borderline", Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 tabular-nums"
            />
          </label>
          <label className="text-xs">
            <span className="mb-1 block font-semibold text-slate-600">SE% alto (vermelho)</span>
            <input
              type="number"
              step={1}
              min={0}
              value={settings.se_pct_high}
              onChange={(e) => patch("se_pct_high", Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 tabular-nums"
            />
          </label>
          <label className="text-xs">
            <span className="mb-1 block font-semibold text-slate-600">SE% médio (âmbar)</span>
            <input
              type="number"
              step={1}
              min={0}
              value={settings.se_pct_medium}
              onChange={(e) => patch("se_pct_medium", Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 tabular-nums"
            />
          </label>
        </div>
      </section>

      {/* Modeling defaults */}
      <section className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <h2 className="text-sm font-bold text-slate-900">Padrões de Modelagem</h2>
        <div className="grid gap-3 sm:grid-cols-2">
          <label className="text-xs">
            <span className="mb-1 block font-semibold text-slate-600">Família padrão</span>
            <select
              value={settings.default_family}
              onChange={(e) => patch("default_family", e.target.value as FamilyType)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5"
            >
              <option value="poisson">Poisson</option>
              <option value="gamma">Gamma</option>
              <option value="tweedie">Tweedie</option>
              <option value="binomial">Binomial</option>
              <option value="gaussian">Gaussian</option>
            </select>
          </label>
          <label className="text-xs">
            <span className="mb-1 block font-semibold text-slate-600">Link padrão</span>
            <select
              value={settings.default_link}
              onChange={(e) => patch("default_link", e.target.value as LinkType)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5"
            >
              <option value="auto">Auto</option>
              <option value="log">Log</option>
              <option value="identity">Identity</option>
              <option value="logit">Logit</option>
            </select>
          </label>
          <label className="flex items-center gap-2 text-xs text-slate-700">
            <input
              type="checkbox"
              checked={settings.default_standardize_numeric}
              onChange={(e) => patch("default_standardize_numeric", e.target.checked)}
              className="rounded border-slate-300 text-indigo-600"
            />
            Padronizar contínuas por padrão
          </label>
          <label className="flex items-center gap-2 text-xs text-slate-700">
            <input
              type="checkbox"
              checked={settings.default_robust_se}
              onChange={(e) => patch("default_robust_se", e.target.checked)}
              className="rounded border-slate-300 text-indigo-600"
            />
            Erros padrão robustos por padrão
          </label>
          <label className="text-xs">
            <span className="mb-1 block font-semibold text-slate-600">Alpha (L2) padrão</span>
            <input
              type="number"
              min={0}
              step={0.001}
              value={settings.default_alpha}
              onChange={(e) => patch("default_alpha", Math.max(0, Number(e.target.value)))}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 tabular-nums"
            />
          </label>
        </div>
      </section>

      {/* One-Way defaults */}
      <section className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <h2 className="text-sm font-bold text-slate-900">Padrões do One-Way</h2>
        <div className="grid gap-3 sm:grid-cols-2">
          <label className="text-xs">
            <span className="mb-1 block font-semibold text-slate-600">Estratégia de faixas</span>
            <select
              value={settings.default_banding_strategy}
              onChange={(e) => patch("default_banding_strategy", e.target.value as BandingStrategy)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5"
            >
              <option value="exposure_quantile">Quantis por Exposição</option>
              <option value="quantile">Quantis</option>
              <option value="equal_width">Largura Igual</option>
              <option value="exact">Valores Exatos</option>
              <option value="custom">Cortes Manuais</option>
            </select>
          </label>
          <label className="text-xs">
            <span className="mb-1 block font-semibold text-slate-600">Nº de faixas</span>
            <input
              type="number"
              min={2}
              max={50}
              value={settings.default_n_bins}
              onChange={(e) => patch("default_n_bins", Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 tabular-nums"
            />
          </label>
          <label className="text-xs">
            <span className="mb-1 block font-semibold text-slate-600">Nível de confiança (IC)</span>
            <select
              value={settings.confidence_level}
              onChange={(e) => patch("confidence_level", Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5"
            >
              <option value={0.9}>90%</option>
              <option value={0.95}>95%</option>
              <option value={0.99}>99%</option>
            </select>
          </label>
          <label className="flex items-center gap-2 text-xs text-slate-700">
            <input
              type="checkbox"
              checked={settings.show_one_way_table}
              onChange={(e) => patch("show_one_way_table", e.target.checked)}
              className="rounded border-slate-300 text-indigo-600"
            />
            Exibir tabela One-Way ao abrir modelo
          </label>
          <label className="flex items-center gap-2 text-xs text-slate-700">
            <input
              type="checkbox"
              checked={settings.show_beta_table}
              onChange={(e) => patch("show_beta_table", e.target.checked)}
              className="rounded border-slate-300 text-indigo-600"
            />
            Exibir tabela de Betas ao abrir modelo
          </label>
        </div>
      </section>

      {/* Notifications */}
      <section className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <h2 className="text-sm font-bold text-slate-900">Notificações</h2>
        <label className="block text-xs">
          <span className="mb-1 block font-semibold text-slate-600">
            Duração do pop-up temporário (segundos)
          </span>
          <input
            type="number"
            min={1}
            max={60}
            step={1}
            value={settings.notification_toast_seconds}
            onChange={(e) => patch("notification_toast_seconds", Number(e.target.value))}
            className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 tabular-nums sm:w-32"
          />
          <span className="mt-1 block text-[11px] text-slate-500">
            Mensagens como “Validar dados” aparecem no canto superior direito e somem após este tempo.
            O histórico permanece na central de notificações.
          </span>
        </label>
      </section>

      {/* Workspace & Sample */}
      <section className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <h2 className="text-sm font-bold text-slate-900">Workspace &amp; Exemplo</h2>
        <label className="block text-xs">
          <span className="mb-1 block font-semibold text-slate-600">Caminho do workspace</span>
          <input
            type="text"
            readOnly
            value={settings.workspace_path ?? ""}
            className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 font-mono text-[11px] text-slate-600"
          />
        </label>
        <label className="block text-xs">
          <span className="mb-1 block font-semibold text-slate-600">
            Linhas do Motor Insurance Portfolio
          </span>
          <input
            type="number"
            min={500}
            max={200000}
            step={500}
            value={settings.sample_n_rows}
            onChange={(e) => patch("sample_n_rows", Number(e.target.value))}
            className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 tabular-nums sm:w-48"
          />
        </label>
      </section>
    </div>
  );
}
