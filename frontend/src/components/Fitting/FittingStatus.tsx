import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { useModelFitting } from "@/hooks/useModelFitting";
import { ChainDiagnostics } from "@/components/Fitting/ChainDiagnostics";
import type { JobStatus } from "@/types";

interface FittingStatusProps {
  /** The ID of the fitting job to monitor. */
  jobId: string | null;
  /** Called when the fitting job completes successfully, with the method used. */
  onFitComplete: (method: string | null) => void;
}

/** Map job status values to human-readable labels. */
const STATUS_LABELS: Record<JobStatus, string> = {
  pending: "Pending",
  running: "Running",
  completed: "Completed",
  failed: "Failed",
};

/** Map job status values to badge variants for visual distinction. */
const STATUS_VARIANTS: Record<JobStatus, "default" | "secondary" | "destructive" | "outline"> = {
  pending: "outline",
  running: "default",
  completed: "secondary",
  failed: "destructive",
};

/** Map method identifiers to display names. */
function formatMethod(method: string | null): string {
  if (!method) return "Determining...";
  switch (method) {
    case "full_gp":
      return "Full Gaussian Process";
    case "hsgp":
      return "HSGP (Hilbert Space Approximate GP)";
    case "comparison":
      return "Comparison (Full GP + HSGP)";
    default:
      return method;
  }
}

/**
 * Displays the progress of a model fitting job.
 *
 * Polls the backend for status updates using the useModelFitting hook
 * and shows the current state: progress message, method used, warnings,
 * and errors. Includes an animated progress indicator while fitting is
 * active, and shows chain diagnostics once fitting completes.
 */
export function FittingStatus({ jobId, onFitComplete }: FittingStatusProps) {
  const { status, progress, method, warnings, error, isPolling } =
    useModelFitting(jobId, onFitComplete);

  if (!jobId) {
    return (
      <div className="mx-auto max-w-3xl">
        <Card>
          <CardHeader>
            <CardTitle>Model Fitting</CardTitle>
            <CardDescription>
              No fitting job started. Go to the Upload step to configure and
              start a model fit.
            </CardDescription>
          </CardHeader>
        </Card>
      </div>
    );
  }

  const isActive = status === "pending" || status === "running";
  const isComplete = status === "completed";
  const isFailed = status === "failed";

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <Card>
        <CardHeader>
          <CardTitle>Model Fitting</CardTitle>
          <CardDescription>
            {isActive
              ? "MCMC sampling is in progress. This may take several minutes depending on dataset size."
              : isComplete
                ? "Fitting completed successfully. Review the diagnostics below."
                : isFailed
                  ? "Fitting encountered an error."
                  : "Initializing..."}
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          {/* Status and method overview */}
          <div className="grid grid-cols-2 gap-4">
            <div className="rounded-md border border-border p-3">
              <p className="text-xs text-muted-foreground">Status</p>
              <div className="mt-1">
                {status ? (
                  <Badge variant={STATUS_VARIANTS[status]}>
                    {STATUS_LABELS[status]}
                  </Badge>
                ) : (
                  <Badge variant="outline">Connecting...</Badge>
                )}
              </div>
            </div>
            <div className="rounded-md border border-border p-3">
              <p className="text-xs text-muted-foreground">Method</p>
              <p className="mt-1 text-sm font-medium">
                {formatMethod(method)}
              </p>
            </div>
          </div>

          <Separator />

          {/* Progress indicator */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <p className="text-sm font-medium">Progress</p>
              {isPolling && (
                <span className="text-xs text-muted-foreground">
                  Polling every 2s
                </span>
              )}
            </div>

            {isActive && (
              <Progress
                value={null}
                className="animate-pulse"
                aria-label="Model fitting in progress"
              />
            )}
            {isComplete && (
              <Progress value={100} aria-label="Model fitting complete" />
            )}
            {isFailed && (
              <Progress
                value={100}
                className="[&>[data-slot=progress-indicator]]:bg-destructive"
                aria-label="Model fitting failed"
              />
            )}

            <p className="text-sm text-muted-foreground">
              {progress || "Waiting for status update..."}
            </p>
          </div>

          {/* Warnings */}
          {warnings.length > 0 && (
            <>
              <Separator />
              <div className="space-y-2">
                <p className="text-sm font-medium">Warnings</p>
                {warnings.map((warning, i) => (
                  <Alert key={i}>
                    <AlertTitle>Diagnostic Warning</AlertTitle>
                    <AlertDescription className="text-sm">
                      {warning}
                    </AlertDescription>
                  </Alert>
                ))}
              </div>
            </>
          )}

          {/* Error details */}
          {isFailed && error && (
            <>
              <Separator />
              <Alert variant="destructive">
                <AlertTitle>Fitting Failed</AlertTitle>
                <AlertDescription className="text-sm">
                  {error}
                </AlertDescription>
              </Alert>
            </>
          )}

          {/* Polling error (transient, non-failed status) */}
          {!isFailed && error && (
            <>
              <Separator />
              <Alert variant="destructive">
                <AlertTitle>Connection Error</AlertTitle>
                <AlertDescription className="text-sm">
                  {error}
                </AlertDescription>
              </Alert>
            </>
          )}
        </CardContent>
      </Card>

      {/* Chain diagnostics — shown once fitting completes */}
      {isComplete && <ChainDiagnostics jobId={jobId} />}
    </div>
  );
}
