export type SemanticType = "categorical" | "ordinal" | "integer" | "float";
export type ColumnRole = "feature" | "target" | "exposure" | "weight" | "ignored";
export type BandingStrategy =
  | "exposure_quantile"
  | "quantile"
  | "equal_width"
  | "custom"
  | "exact";

export type FamilyType = "poisson" | "gamma" | "tweedie" | "binomial" | "gaussian";
export type LinkType = "auto" | "log" | "identity" | "logit";
export type TermType = "categorical" | "ordinal" | "linear";

export interface DisplayBandingSpec {
  strategy: BandingStrategy;
  n_bins: number;
  custom_cuts?: number[] | null;
}

export interface ColumnSchema {
  name: string;
  raw_dtype: string;
  semantic_type: SemanticType;
  role: ColumnRole;
  ordinal_order?: string[] | null;
  display_banding?: DisplayBandingSpec | null;
  description: string;
  can_be_linear: boolean;
}

export interface ColumnProfile {
  name: string;
  raw_dtype: string;
  n_rows: number;
  n_null: number;
  null_pct: number;
  n_unique: number;
  min_value: number | string | null;
  median_value: number | null;
  mean_value: number | null;
  max_value: number | string | null;
  std_value: number | null;
  top_values: { value: string; count: number; pct: number }[];
  can_be_linear: boolean;
}

export interface DatasetSchema {
  dataset_id: string;
  name: string;
  n_rows: number;
  n_cols: number;
  columns: ColumnSchema[];
}

export interface DatasetRecord {
  id: string;
  name: string;
  source_filename: string;
  n_rows: number;
  n_cols: number;
  created_at: string;
  updated_at: string;
}

export interface DatasetDetail {
  dataset: DatasetRecord;
  schema: DatasetSchema;
  profiles: ColumnProfile[];
  preview: Record<string, unknown>[];
}

export interface BandingPreviewResponse {
  dataset_id: string;
  variable: string;
  semantic_type: SemanticType;
  cuts: number[];
  bands: {
    band_index: number;
    label: string;
    n_obs: number;
    obs_pct: number;
    exposure: number;
    exposure_pct: number;
  }[];
}

export interface ColumnLevelsResponse {
  column: string;
  recommended_base: string | null;
  levels: {
    level: string;
    n_obs: number;
    exposure: number;
    exposure_pct: number;
  }[];
}

export type TransformKind =
  | "identity"
  | "log"
  | "log1p"
  | "sqrt"
  | "poly"
  | "clip"
  | "group"
  | "manual";

export type MissingStrategy =
  | "level"
  | "impute_constant"
  | "impute_median"
  | "impute_mean"
  | "error";

export interface TransformSpec {
  kind: TransformKind;
  degree?: number;
  clip_min?: number | null;
  clip_max?: number | null;
  group_map?: Record<string, string> | null;
  expression?: string | null;
}

export interface MissingPolicy {
  strategy: MissingStrategy;
  missing_level?: string;
  fill_value?: number | string | null;
}

export interface ColumnModelingSettings {
  column: string;
  missing: MissingPolicy;
}

export interface TermSpec {
  column: string;
  term_type: TermType;
  base_level?: string | null;
  variant_id?: string;
  label?: string;
  transform?: TransformSpec;
}

/** UI state for one predictor column (collapsible group). */
export interface TermVariant {
  id: string;
  label: string;
  included: boolean;
  term_type: TermType;
  base_level?: string | null;
  transform: TransformSpec;
}

export interface VariableModelingConfig {
  column: string;
  enabled: boolean;
  settings: ColumnModelingSettings;
  variants: TermVariant[];
}

export type SignificanceCriterion = "pvalue" | "se_pct" | "combined";

export interface AppSettings {
  significance_criterion: SignificanceCriterion;
  p_insignificant: number;
  p_borderline: number;
  se_pct_high: number;
  se_pct_medium: number;
  default_family: FamilyType;
  default_link: LinkType;
  default_standardize_numeric: boolean;
  default_robust_se: boolean;
  default_alpha: number;
  default_banding_strategy: BandingStrategy;
  default_n_bins: number;
  confidence_level: number;
  show_one_way_table: boolean;
  show_beta_table: boolean;
  sample_n_rows: number;
  /** Seconds temporary toast pop-ups remain visible */
  notification_toast_seconds: number;
  /** Read-only workspace root returned by GET /api/settings */
  workspace_path?: string;
}

export interface ModelSpec {
  dataset_id: string;
  name: string;
  description?: string;
  family: FamilyType;
  link: LinkType;
  tweedie_power: number;
  target: string;
  exposure?: string | null;
  weight?: string | null;
  terms: TermSpec[];
  interactions?: { left: string; right: string }[];
  column_settings?: ColumnModelingSettings[];
  standardize_numeric: boolean;
  alpha: number;
  l1_ratio: number;
  robust_se: boolean;
  parent_model_id?: string | null;
}

export interface ValidationIssue {
  severity: "error" | "warning";
  column: string | null;
  code: string;
  message: string;
}

export interface ParameterRow {
  term: string;
  level: string;
  term_type: string;
  is_base: boolean;
  beta: number;
  se: number | null;
  se_pct: number | null;
  p_value: number | null;
  relativity: number | null;
  ci_low: number | null;
  ci_high: number | null;
  exposure: number;
  exposure_pct: number;
  n_obs: number;
  scale_note: string;
  variant_id?: string;
  label?: string;
  source_column?: string;
}

export interface ModelMetrics {
  n_obs: number;
  n_params: number;
  deviance: number;
  null_deviance: number;
  deviance_explained_pct: number;
  log_likelihood: number | null;
  aic: number | null;
  bic: number | null;
  dispersion: number | null;
  total_exposure: number;
  observed_mean: number;
  fitted_mean: number;
  actual_to_expected: number;
  converged: boolean;
  n_iter: number;
}

export interface ModelRecord {
  id: string;
  dataset_id: string;
  name: string;
  description: string;
  family: FamilyType;
  link: string;
  target: string;
  exposure: string | null;
  weight: string | null;
  spec: ModelSpec;
  metrics: ModelMetrics;
  warnings: ValidationIssue[];
  fit_time_ms: number;
  parent_model_id: string | null;
  created_at: string;
}

export interface ModelDetailResponse {
  model: ModelRecord;
  parameter_table: ParameterRow[];
  base_levels: Record<string, string>;
  numeric_scalers: Record<string, Record<string, number | boolean>>;
  is_draft?: boolean;
}

export interface DraftBuilderState {
  modelName: string;
  /** Label shown for the draft in the model list. */
  draftLabel?: string;
  family: FamilyType;
  link: LinkType;
  tweediePower: number;
  target: string;
  exposure: string;
  weight: string;
  standardizeNumeric: boolean;
  robustSe: boolean;
  alpha: number;
  variableConfigs: Record<string, VariableModelingConfig>;
  /** Display order of candidate feature columns in the Builder. */
  featureOrder?: string[];
  editingSourceId: string | null;
  selectedVar: string | null;
}

export interface OneWayPoint {
  band_index: number;
  label: string;
  n_obs: number;
  exposure: number;
  exposure_pct: number;
  x_mean: number | null;
  observed: number;
  fitted_avg: number;
  actual_to_expected: number | null;
  observed_rel: number;
  fitted_rel: number;
  is_base: boolean;
  beta: number | null;
  se: number | null;
  lp_low: number | null;
  lp_high: number | null;
  relativity: number | null;
  rel_ci_low: number | null;
  rel_ci_high: number | null;
  model_base: number | null;
  model_base_low: number | null;
  model_base_high: number | null;
}

export interface OneWayDiagnosticResponse {
  model_id: string | null;
  dataset_id: string;
  variable: string;
  semantic_type: SemanticType;
  is_numeric: boolean;
  is_modeled: boolean;
  term_type: TermType | null;
  base_level: string | null;
  ref_value: number | null;
  family: FamilyType | null;
  link: string | null;
  is_multiplicative: boolean;
  univariate?: boolean;
  portfolio_observed: number;
  portfolio_fitted: number;
  total_exposure: number;
  display_banding: DisplayBandingSpec | null;
  cuts: number[];
  points: OneWayPoint[];
  factor_table: ParameterRow[];
  confidence_level?: number;
}
