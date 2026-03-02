/**
 * API client for the ClearClass backend.
 *
 * All functions throw on non-2xx responses with the server's error message.
 * The base URL is read from VITE_API_URL (defaults to http://localhost:8000).
 */

import type {
  UploadResponse,
  FitRequest,
  FitStatusResponse,
  PredictionResponse,
  DiagnosticsResponse,
  FeatureRelevanceResponse,
  ComparisonResponse,
  ExportResponse,
  PosteriorSamplesResponse,
} from "@/types";

const BASE_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

/** Shared error handling for all API calls. */
async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let message: string;
    try {
      const body = await response.json();
      message = body.detail ?? body.message ?? response.statusText;
    } catch {
      message = response.statusText;
    }
    throw new Error(`API error (${response.status}): ${message}`);
  }
  return response.json() as Promise<T>;
}

// --- Upload ---

/** Upload a CSV file for column analysis and validation. */
export async function uploadCSV(file: File): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);

  const response = await fetch(`${BASE_URL}/api/upload`, {
    method: "POST",
    body: form,
  });
  return handleResponse<UploadResponse>(response);
}

/** Load the built-in demo churn dataset. */
export async function loadDemo(): Promise<UploadResponse> {
  const response = await fetch(`${BASE_URL}/api/demo/load`);
  return handleResponse<UploadResponse>(response);
}

// --- Fitting ---

/** Start a model fitting job. Returns immediately with job status (202). */
export async function startFitting(
  config: FitRequest,
): Promise<FitStatusResponse> {
  const response = await fetch(`${BASE_URL}/api/fit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  });
  return handleResponse<FitStatusResponse>(response);
}

/** Poll the status of a fitting job. */
export async function getFitStatus(
  jobId: string,
): Promise<FitStatusResponse> {
  const response = await fetch(`${BASE_URL}/api/fit/${jobId}/status`);
  return handleResponse<FitStatusResponse>(response);
}

// --- Results ---

/** Get per-observation predictions with credible intervals. */
export async function getPredictions(
  jobId: string,
): Promise<PredictionResponse> {
  const response = await fetch(
    `${BASE_URL}/api/results/${jobId}/predictions`,
  );
  return handleResponse<PredictionResponse>(response);
}

/** Get MCMC diagnostics for a fitted model. */
export async function getDiagnostics(
  jobId: string,
): Promise<DiagnosticsResponse> {
  const response = await fetch(
    `${BASE_URL}/api/results/${jobId}/diagnostics`,
  );
  return handleResponse<DiagnosticsResponse>(response);
}

/** Get feature relevance from ARD length-scale posteriors. */
export async function getFeatureRelevance(
  jobId: string,
): Promise<FeatureRelevanceResponse> {
  const response = await fetch(
    `${BASE_URL}/api/results/${jobId}/feature-relevance`,
  );
  return handleResponse<FeatureRelevanceResponse>(response);
}

/** Get side-by-side comparison of full GP and HSGP (comparison mode only). */
export async function getComparison(
  jobId: string,
): Promise<ComparisonResponse> {
  const response = await fetch(
    `${BASE_URL}/api/results/${jobId}/comparison`,
  );
  return handleResponse<ComparisonResponse>(response);
}

/** Get raw posterior samples for a single observation. */
export async function getPosteriorSamples(
  jobId: string,
  obsIndex: number,
): Promise<PosteriorSamplesResponse> {
  const response = await fetch(
    `${BASE_URL}/api/results/${jobId}/posterior-samples/${obsIndex}`,
  );
  return handleResponse<PosteriorSamplesResponse>(response);
}

// --- Export ---

/** Export predictions as CSV. */
export async function exportCSV(jobId: string): Promise<ExportResponse> {
  const response = await fetch(`${BASE_URL}/api/export/${jobId}/csv`);
  return handleResponse<ExportResponse>(response);
}

/** Export model summary as markdown. */
export async function exportMarkdown(
  jobId: string,
): Promise<ExportResponse> {
  const response = await fetch(`${BASE_URL}/api/export/${jobId}/markdown`);
  return handleResponse<ExportResponse>(response);
}
