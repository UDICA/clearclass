import { useState, useEffect, useCallback, useRef } from "react";
import { getFitStatus } from "@/services/api";
import type { JobStatus, FitStatusResponse } from "@/types";

/** Polling interval in milliseconds. */
const POLL_INTERVAL_MS = 2000;

/** Statuses that indicate the job is still in progress and should be polled. */
const ACTIVE_STATUSES: ReadonlySet<JobStatus> = new Set(["pending", "running"]);

interface UseModelFittingReturn {
  /** Current job status (null before first poll response). */
  status: JobStatus | null;
  /** Human-readable progress message from the backend. */
  progress: string;
  /** Fitting method in use (e.g., "full_gp", "hsgp", "comparison"). */
  method: string | null;
  /** Diagnostic warnings from the backend (divergences, low ESS, etc.). */
  warnings: string[];
  /** Error message if the job failed. */
  error: string | null;
  /** Whether the hook is actively polling the backend. */
  isPolling: boolean;
}

/**
 * Hook that polls the backend for model fitting status updates.
 *
 * Starts polling automatically when a non-null jobId is provided.
 * Polls every 2 seconds while the job status is "pending" or "running".
 * Stops polling when the status reaches "completed" or "failed".
 * Calls the onComplete callback when the job completes successfully.
 *
 * Cleans up the polling interval on unmount or when jobId changes.
 */
export function useModelFitting(
  jobId: string | null,
  onComplete?: (method: string | null) => void,
): UseModelFittingReturn {
  const [status, setStatus] = useState<JobStatus | null>(null);
  const [progress, setProgress] = useState("");
  const [method, setMethod] = useState<string | null>(null);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [isPolling, setIsPolling] = useState(false);

  // Ref to avoid stale closure for the onComplete callback in the interval
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  /** Apply a status response to local state. */
  const applyStatus = useCallback((data: FitStatusResponse) => {
    setStatus(data.status);
    setProgress(data.progress);
    setMethod(data.method_used);
    setWarnings(data.warnings);
    setError(data.error);
  }, []);

  // Main polling effect
  useEffect(() => {
    if (!jobId) {
      // No job to poll — reset state
      setStatus(null);
      setProgress("");
      setMethod(null);
      setWarnings([]);
      setError(null);
      setIsPolling(false);
      return;
    }

    // Capture as non-null for use inside the closure
    const currentJobId = jobId;

    let intervalId: ReturnType<typeof setInterval> | null = null;
    let cancelled = false;

    async function poll() {
      if (cancelled) return;

      try {
        const data = await getFitStatus(currentJobId);
        if (cancelled) return;

        applyStatus(data);

        if (!ACTIVE_STATUSES.has(data.status)) {
          // Job is done — stop polling
          setIsPolling(false);
          if (intervalId !== null) {
            clearInterval(intervalId);
            intervalId = null;
          }

          if (data.status === "completed") {
            onCompleteRef.current?.(data.method_used);
          }
        }
      } catch (err) {
        if (cancelled) return;
        // Network/API error during polling — surface it but keep polling
        // in case it's a transient failure
        const message =
          err instanceof Error ? err.message : "Failed to fetch fitting status.";
        setError(message);
      }
    }

    // Fire the first poll immediately, then set up the interval
    setIsPolling(true);
    setError(null);
    poll();

    intervalId = setInterval(poll, POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      if (intervalId !== null) {
        clearInterval(intervalId);
      }
      setIsPolling(false);
    };
  }, [jobId, applyStatus]);

  return { status, progress, method, warnings, error, isPolling };
}
