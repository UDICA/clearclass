import { useState, useEffect } from "react";
import { getPosteriorSamples } from "@/services/api";

interface UsePosteriorSamplesReturn {
  /** Raw posterior samples for the selected observation, null while loading or if none selected. */
  samples: number[] | null;
  /** Whether a fetch is in flight. */
  isLoading: boolean;
  /** Error message if the fetch failed, null otherwise. */
  error: string | null;
}

/**
 * Hook that fetches posterior samples for a specific observation on demand.
 *
 * Only fires when both jobId and obsIndex are non-null. Cancels in-flight
 * requests when the obsIndex changes or the component unmounts.
 */
export function usePosteriorSamples(
  jobId: string,
  obsIndex: number | null,
): UsePosteriorSamplesReturn {
  const [samples, setSamples] = useState<number[] | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (obsIndex === null) {
      setSamples(null);
      setIsLoading(false);
      setError(null);
      return;
    }

    let cancelled = false;

    async function fetchSamples() {
      setIsLoading(true);
      setError(null);

      try {
        const result = await getPosteriorSamples(jobId, obsIndex as number);
        if (!cancelled) {
          setSamples(result.samples);
        }
      } catch (err) {
        if (!cancelled) {
          const message =
            err instanceof Error
              ? err.message
              : "Failed to fetch posterior samples.";
          setError(message);
          setSamples(null);
        }
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    }

    fetchSamples();

    return () => {
      cancelled = true;
    };
  }, [jobId, obsIndex]);

  return { samples, isLoading, error };
}
