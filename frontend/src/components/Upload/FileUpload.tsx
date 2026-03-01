import { useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Alert, AlertDescription } from "@/components/ui/alert";
import type { UploadStatus } from "@/hooks/useUpload";

interface FileUploadProps {
  /** Current upload status. */
  status: UploadStatus;
  /** Error message to display, if any. */
  error: string | null;
  /** Called when the user drops or selects a CSV file. */
  onUpload: (file: File) => void;
  /** Called when the user clicks "Load Demo Data". */
  onLoadDemo: () => void;
  /** Called when the user wants to upload a different file. */
  onReset: () => void;
}

/**
 * File upload component with drag-and-drop zone and demo data button.
 *
 * Keyboard accessible: the dropzone is focusable and activates on Enter/Space.
 * The "Load Demo Data" button is a standard button element.
 */
export function FileUpload({
  status,
  error,
  onUpload,
  onLoadDemo,
  onReset,
}: FileUploadProps) {
  const onDrop = useCallback(
    (acceptedFiles: File[]) => {
      if (acceptedFiles.length > 0) {
        onUpload(acceptedFiles[0]);
      }
    },
    [onUpload],
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { "text/csv": [".csv"] },
    maxFiles: 1,
    disabled: status === "uploading",
  });

  const isUploading = status === "uploading";

  return (
    <Card>
      <CardHeader>
        <CardTitle>Data Upload</CardTitle>
        <CardDescription>
          Upload a CSV file with a binary target column and numerical
          features, or load the built-in demo dataset.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Drag-and-drop zone */}
        <div
          {...getRootProps()}
          className={`
            flex cursor-pointer flex-col items-center justify-center
            rounded-lg border-2 border-dashed p-8 text-center
            transition-colors focus-visible:outline-none focus-visible:ring-2
            focus-visible:ring-ring focus-visible:ring-offset-2
            ${isDragActive ? "border-primary bg-primary/5" : "border-muted-foreground/25 hover:border-primary/50"}
            ${isUploading ? "pointer-events-none opacity-50" : ""}
          `}
          role="button"
          tabIndex={0}
          aria-label="Upload CSV file. Click or drag and drop."
          aria-disabled={isUploading}
        >
          <input {...getInputProps()} aria-label="File input" />
          {isUploading ? (
            <div className="space-y-2">
              <div className="text-sm font-medium text-muted-foreground">
                Processing...
              </div>
              <div className="text-xs text-muted-foreground">
                Validating columns and computing statistics
              </div>
            </div>
          ) : isDragActive ? (
            <div className="text-sm font-medium text-primary">
              Drop the CSV file here
            </div>
          ) : (
            <div className="space-y-2">
              <div className="text-sm font-medium">
                Drag &amp; drop a CSV file here, or click to browse
              </div>
              <div className="text-xs text-muted-foreground">
                Only .csv files are accepted
              </div>
            </div>
          )}
        </div>

        {/* Separator */}
        <div className="relative">
          <div className="absolute inset-0 flex items-center">
            <span className="w-full border-t" />
          </div>
          <div className="relative flex justify-center text-xs uppercase">
            <span className="bg-card px-2 text-muted-foreground">or</span>
          </div>
        </div>

        {/* Demo data button */}
        <div className="flex justify-center">
          <Button
            variant="outline"
            onClick={onLoadDemo}
            disabled={isUploading}
            aria-label="Load demo churn dataset"
          >
            {isUploading ? "Loading..." : "Load Demo Data"}
          </Button>
        </div>

        {/* Error display */}
        {error && (
          <Alert variant="destructive">
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}

        {/* Reset button (visible after success or error) */}
        {(status === "success" || status === "error") && (
          <div className="flex justify-center">
            <Button variant="ghost" size="sm" onClick={onReset}>
              Upload a different file
            </Button>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
