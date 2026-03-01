import { useState, useCallback } from "react";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { exportCSV, exportMarkdown } from "@/services/api";
import type { ExportResponse } from "@/types";

interface ExportPanelProps {
  /** The job ID for the completed fitting job. */
  jobId: string;
}

/**
 * Export panel with buttons to download predictions as CSV or
 * a model summary as markdown.
 *
 * Each button calls the corresponding backend endpoint, creates a blob URL
 * from the response content, and triggers a browser download.
 */
export function ExportPanel({ jobId }: ExportPanelProps) {
  const [csvLoading, setCsvLoading] = useState(false);
  const [mdLoading, setMdLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  /** Trigger a browser download from an ExportResponse. */
  const triggerDownload = useCallback((data: ExportResponse) => {
    const blob = new Blob([data.content], { type: data.content_type });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = data.filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }, []);

  const handleExportCSV = useCallback(async () => {
    setCsvLoading(true);
    setError(null);
    try {
      const data = await exportCSV(jobId);
      triggerDownload(data);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to export CSV.";
      setError(message);
    } finally {
      setCsvLoading(false);
    }
  }, [jobId, triggerDownload]);

  const handleExportMarkdown = useCallback(async () => {
    setMdLoading(true);
    setError(null);
    try {
      const data = await exportMarkdown(jobId);
      triggerDownload(data);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to export markdown.";
      setError(message);
    } finally {
      setMdLoading(false);
    }
  }, [jobId, triggerDownload]);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Export Results</CardTitle>
        <CardDescription>
          Download predictions with credible intervals as CSV, or the full
          model summary (diagnostics, feature relevance) as markdown.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="flex flex-wrap gap-3">
          <Button
            onClick={handleExportCSV}
            disabled={csvLoading || mdLoading}
            variant="outline"
          >
            {csvLoading ? "Exporting..." : "Export CSV"}
          </Button>
          <Button
            onClick={handleExportMarkdown}
            disabled={csvLoading || mdLoading}
            variant="outline"
          >
            {mdLoading ? "Exporting..." : "Export Markdown"}
          </Button>
        </div>

        {error && (
          <Alert variant="destructive">
            <AlertTitle>Export Error</AlertTitle>
            <AlertDescription className="text-sm">{error}</AlertDescription>
          </Alert>
        )}
      </CardContent>
    </Card>
  );
}
