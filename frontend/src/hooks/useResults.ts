import { useState, useEffect } from "react";
import {
  getPredictions,
  getDiagnostics,
  getFeatureRelevance,
  getComparison,
} from "@/services/api";
import type {
  PredictionResponse,
  DiagnosticsResponse,
  FeatureRelevanceResponse,
  ComparisonResponse,
} from "@/types";

interface UseResultsReturn {
  /** Per-observation predictions with credible intervals. */
  predictions: PredictionResponse | null;
  /** MCMC diagnostics summary. */
  diagnostics: DiagnosticsResponse | null;
  /** ARD length-scale feature relevance data. */
  featureRelevance: FeatureRelevanceResponse | null;
  /** Side-by-side comparison of full GP and HSGP (null unless comparison mode). */
  comparison: ComparisonResponse | null;
  /** Whether any data is still loading. */
  isLoading: boolean;
  /** Error message if any request failed, null otherwise. */
  error: string | null;
}

/**
 * Hook that fetches all results data for a completed fitting job.
 *
 * Fires all requests in parallel on mount (when jobId is non-null).
 * Does not poll — fetches once and caches the results in local state.
 * If isComparison is true, also fetches the comparison endpoint.
 */
export function useResults(
  jobId: string | null,
  isComparison: boolean,
): UseResultsReturn {
  const [predictions, setPredictions] = useState<PredictionResponse | null>(
    null,
  );
  const [diagnostics, setDiagnostics] =
    useState<DiagnosticsResponse | null>(null);
  const [featureRelevance, setFeatureRelevance] =
    useState<FeatureRelevanceResponse | null>(null);
  const [comparison, setComparison] = useState<ComparisonResponse | null>(
    null,
  );
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!jobId) {
      setPredictions(null);
      setDiagnostics(null);
      setFeatureRelevance(null);
      setComparison(null);
      setIsLoading(false);
      setError(null);
      return;
    }

    let cancelled = false;

    async function fetchAll() {
      setIsLoading(true);
      setError(null);

      try {
        // Fire all requests in parallel
        const requests: [
          Promise<PredictionResponse>,
          Promise<DiagnosticsResponse>,
          Promise<FeatureRelevanceResponse>,
          Promise<ComparisonResponse | null>,
        ] = [
          getPredictions(jobId),
          getDiagnostics(jobId),
          getFeatureRelevance(jobId),
          isComparison ? getComparison(jobId) : Promise.resolve(null),
        ];

        const [pred, diag, feat, comp] = await Promise.all(requests);

        if (!cancelled) {
          setPredictions(pred);
          setDiagnostics(diag);
          setFeatureRelevance(feat);
          setComparison(comp);
        }
      } catch (err) {
        if (!cancelled) {
          const message =
            err instanceof Error
              ? err.message
              : "Failed to fetch results.";
          setError(message);
        }
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    }

    fetchAll();

    return () => {
      cancelled = true;
    };
  }, [jobId, isComparison]);

  return {
    predictions,
    diagnostics,
    featureRelevance,
    comparison,
    isLoading,
    error,
  };
}
