import { useState, useCallback } from "react";
import { FileUpload } from "@/components/Upload/FileUpload";
import { DataSummary } from "@/components/Upload/DataSummary";
import { ConfigPanel } from "@/components/Upload/ConfigPanel";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { useUpload } from "@/hooks/useUpload";
import type { FitRequest, UploadResponse } from "@/types";

interface UploadViewProps {
  /** Current upload data (null if nothing uploaded yet). */
  uploadData: UploadResponse | null;
  /** Called when upload or demo load succeeds. */
  onUploadComplete: (data: UploadResponse) => void;
  /** Called when the user submits the fit configuration. */
  onStartFitting: (config: FitRequest) => void;
  /** Whether the fit request is currently being submitted. */
  isFitStarting: boolean;
  /** Error from the fit start attempt, if any. */
  fitStartError: string | null;
}

/**
 * Composite view for the Upload step. Orchestrates the three sub-components:
 *   1. FileUpload — drag-and-drop or demo data loading
 *   2. DataSummary — column analysis and target confirmation (after upload)
 *   3. ConfigPanel — method, split, comparison settings (after upload)
 */
export function UploadView({
  uploadData,
  onUploadComplete,
  onStartFitting,
  isFitStarting,
  fitStartError,
}: UploadViewProps) {
  const [selectedTarget, setSelectedTarget] = useState<string>(
    uploadData?.columns.target_column ?? "",
  );

  // When upload succeeds, set the detected target column and notify parent
  const handleSuccess = useCallback(
    (data: UploadResponse) => {
      setSelectedTarget(data.columns.target_column);
      onUploadComplete(data);
    },
    [onUploadComplete],
  );

  const { status, error, upload, loadDemoData, reset } =
    useUpload(handleSuccess);

  // Effective target: use local state, falling back to upload response
  const effectiveTarget =
    selectedTarget || uploadData?.columns.target_column || "";

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <FileUpload
        status={status}
        error={error}
        onUpload={upload}
        onLoadDemo={loadDemoData}
        onReset={reset}
      />

      {uploadData && (
        <>
          <DataSummary
            data={uploadData}
            selectedTarget={effectiveTarget}
            onTargetChange={setSelectedTarget}
          />

          <ConfigPanel
            datasetId={uploadData.dataset_id}
            targetColumn={effectiveTarget}
            stats={uploadData.stats}
            onStartFitting={onStartFitting}
            isSubmitting={isFitStarting}
          />

          {fitStartError && (
            <Alert variant="destructive">
              <AlertDescription>{fitStartError}</AlertDescription>
            </Alert>
          )}
        </>
      )}
    </div>
  );
}
