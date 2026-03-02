/**
 * TypeScript type definitions matching the backend API schemas.
 *
 * These mirror the Pydantic models in backend/src/api/schemas.py exactly,
 * ensuring type safety across the API boundary.
 */

// --- Enums ---

/** Model selection method for fitting requests. */
export type FitMethod = "auto" | "full" | "hsgp";

/** Status of an asynchronous model fitting job. */
export type JobStatus = "pending" | "running" | "completed" | "failed";

// --- Column Analysis ---

/** Summary of columns kept and dropped during validation. */
export interface ColumnInfo {
  target_column: string;
  kept_columns: string[];
  dropped_columns: string[];
  drop_reasons: Record<string, string>;
  warnings: string[];
}

/** Basic statistics about the uploaded dataset. */
export interface DatasetStats {
  n_rows: number;
  n_features: number;
  class_balance: number;
}

// --- Upload ---

/** Response from the upload endpoint. */
export interface UploadResponse {
  dataset_id: string;
  columns: ColumnInfo;
  stats: DatasetStats;
}

// --- Fit Request / Status ---

/** Request body to start a model fitting job. */
export interface FitRequest {
  dataset_id: string;
  target_column: string;
  method: FitMethod;
  comparison_mode: boolean;
  train_split: number;
}

/** Status of a model fitting job. */
export interface FitStatusResponse {
  job_id: string;
  status: JobStatus;
  method_used: string | null;
  progress: string;
  warnings: string[];
  error: string | null;
}

// --- Prediction Results ---

/** Prediction for a single observation. */
export interface ObservationPrediction {
  index: number;
  posterior_mean: number;
  posterior_median: number;
  ci_50_lower: number;
  ci_50_upper: number;
  ci_80_lower: number;
  ci_80_upper: number;
  ci_95_lower: number;
  ci_95_upper: number;
  high_uncertainty: boolean;
  boundary_straddle: boolean;
  true_label: number | null;
  split: string;
}

/** Per-observation predictions with credible intervals. */
export interface PredictionResponse {
  job_id: string;
  method: string;
  train_predictions: ObservationPrediction[];
  test_predictions: ObservationPrediction[];
  n_high_uncertainty: number;
  n_boundary_straddle: number;
}

// --- Diagnostics ---

/** MCMC diagnostics summary for a fitted model. */
export interface DiagnosticsResponse {
  job_id: string;
  method: string;
  rhat: Record<string, number>;
  ess_bulk: Record<string, number>;
  ess_tail: Record<string, number>;
  n_divergences: number;
  warnings: string[];
  fit_time_seconds: number;
  n_chains: number;
  n_samples_per_chain: number;
}

// --- Feature Relevance ---

/** Posterior summary for a single feature's ARD length-scale. */
export interface FeatureLengthScale {
  feature_index: number;
  feature_name: string;
  mean: number;
  median: number;
  ci_95_lower: number;
  ci_95_upper: number;
  rank: number;
}

/** Feature relevance from ARD length-scale posteriors. */
export interface FeatureRelevanceResponse {
  job_id: string;
  method: string;
  features: FeatureLengthScale[];
}

// --- Comparison ---

/** Aggregate metrics comparing full GP and HSGP on the same data. */
export interface ComparisonMetrics {
  rmse_posterior_means: number;
  mean_ci_overlap: number;
  mean_absolute_diff: number;
}

/** Side-by-side comparison of full GP and HSGP results. */
export interface ComparisonResponse {
  job_id: string;
  metrics: ComparisonMetrics;
  gp_predictions: PredictionResponse;
  hsgp_predictions: PredictionResponse;
}

// --- Export ---

/** Export result containing generated content. */
export interface ExportResponse {
  content: string;
  content_type: string;
  filename: string;
}

// --- Posterior Samples ---

/** Raw posterior samples for a single observation's P(y=1|x). */
export interface PosteriorSamplesResponse {
  job_id: string;
  obs_index: number;
  split: string;
  samples: number[];
  n_samples: number;
}

// --- App-level types (not from backend) ---

/** Navigation view within the application. */
export type AppView = "upload" | "fitting" | "results";
