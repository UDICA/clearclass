import { useState, useCallback } from "react";
import { uploadCSV, loadDemo } from "@/services/api";
import type { UploadResponse } from "@/types";

/** Upload workflow states. */
export type UploadStatus = "idle" | "uploading" | "success" | "error";

interface UseUploadReturn {
  /** Current upload status. */
  status: UploadStatus;
  /** Upload response on success, null otherwise. */
  data: UploadResponse | null;
  /** Error message on failure, null otherwise. */
  error: string | null;
  /** Upload a CSV file. */
  upload: (file: File) => Promise<void>;
  /** Load the built-in demo dataset. */
  loadDemoData: () => Promise<void>;
  /** Reset to idle state (e.g., to upload a different file). */
  reset: () => void;
}

/**
 * Hook managing the file upload lifecycle.
 *
 * Handles both CSV file uploads and demo data loading through the same
 * state machine: idle -> uploading -> success | error.
 *
 * @param onSuccess - Called with the upload response when upload succeeds.
 */
export function useUpload(
  onSuccess?: (data: UploadResponse) => void,
): UseUploadReturn {
  const [status, setStatus] = useState<UploadStatus>("idle");
  const [data, setData] = useState<UploadResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleSuccess = useCallback(
    (response: UploadResponse) => {
      setData(response);
      setStatus("success");
      setError(null);
      onSuccess?.(response);
    },
    [onSuccess],
  );

  const handleError = useCallback((err: unknown) => {
    const message =
      err instanceof Error ? err.message : "Upload failed unexpectedly.";
    setError(message);
    setStatus("error");
  }, []);

  const upload = useCallback(
    async (file: File) => {
      setStatus("uploading");
      setError(null);
      try {
        const response = await uploadCSV(file);
        handleSuccess(response);
      } catch (err) {
        handleError(err);
      }
    },
    [handleSuccess, handleError],
  );

  const loadDemoData = useCallback(async () => {
    setStatus("uploading");
    setError(null);
    try {
      const response = await loadDemo();
      handleSuccess(response);
    } catch (err) {
      handleError(err);
    }
  }, [handleSuccess, handleError]);

  const reset = useCallback(() => {
    setStatus("idle");
    setData(null);
    setError(null);
  }, []);

  return { status, data, error, upload, loadDemoData, reset };
}
