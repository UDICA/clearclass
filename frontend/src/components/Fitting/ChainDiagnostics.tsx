import { useState, useEffect } from "react";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Separator } from "@/components/ui/separator";
import { getDiagnostics } from "@/services/api";
import type { DiagnosticsResponse } from "@/types";

/** Rhat values above this threshold indicate convergence concerns. */
const RHAT_THRESHOLD = 1.01;

/** ESS values below this threshold are considered low. */
const ESS_LOW_THRESHOLD = 400;

interface ChainDiagnosticsProps {
  /** The ID of the completed fitting job to fetch diagnostics for. */
  jobId: string;
}

/**
 * Displays MCMC chain health information after fitting completes.
 *
 * Fetches diagnostics from the backend and shows: fit time, chain
 * configuration, divergence count, Rhat convergence values, effective
 * sample size (bulk and tail), and any diagnostic warnings. Values
 * that indicate potential problems are highlighted.
 */
export function ChainDiagnostics({ jobId }: ChainDiagnosticsProps) {
  const [diagnostics, setDiagnostics] = useState<DiagnosticsResponse | null>(
    null,
  );
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;

    async function fetchDiagnostics() {
      setLoading(true);
      setError(null);
      try {
        const data = await getDiagnostics(jobId);
        if (!cancelled) {
          setDiagnostics(data);
        }
      } catch (err) {
        if (!cancelled) {
          const message =
            err instanceof Error
              ? err.message
              : "Failed to fetch diagnostics.";
          setError(message);
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    fetchDiagnostics();
    return () => {
      cancelled = true;
    };
  }, [jobId]);

  if (loading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Chain Diagnostics</CardTitle>
          <CardDescription>Loading diagnostics...</CardDescription>
        </CardHeader>
      </Card>
    );
  }

  if (error) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Chain Diagnostics</CardTitle>
        </CardHeader>
        <CardContent>
          <Alert variant="destructive">
            <AlertTitle>Error</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        </CardContent>
      </Card>
    );
  }

  if (!diagnostics) {
    return null;
  }

  const hasDivergences = diagnostics.n_divergences > 0;

  // Identify problematic Rhat values
  const rhatEntries = Object.entries(diagnostics.rhat);
  const badRhat = rhatEntries.filter(([, v]) => v > RHAT_THRESHOLD);

  // Identify low ESS values (bulk and tail)
  const essBulkEntries = Object.entries(diagnostics.ess_bulk);
  const essTailEntries = Object.entries(diagnostics.ess_tail);
  const lowEssBulk = essBulkEntries.filter(([, v]) => v < ESS_LOW_THRESHOLD);
  const lowEssTail = essTailEntries.filter(([, v]) => v < ESS_LOW_THRESHOLD);

  const hasProblems =
    hasDivergences ||
    badRhat.length > 0 ||
    lowEssBulk.length > 0 ||
    lowEssTail.length > 0;

  // Format fit time
  const fitTimeFormatted = formatFitTime(diagnostics.fit_time_seconds);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Chain Diagnostics</CardTitle>
        <CardDescription>
          MCMC sampling health summary.
          {hasProblems
            ? " Some diagnostics need attention — see details below."
            : " All diagnostics look healthy."}
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-5">
        {/* Sampling configuration */}
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
          <StatCell label="Fit time" value={fitTimeFormatted} />
          <StatCell
            label="Chains"
            value={diagnostics.n_chains.toString()}
          />
          <StatCell
            label="Samples / chain"
            value={diagnostics.n_samples_per_chain.toLocaleString()}
          />
          <StatCell
            label="Total samples"
            value={(
              diagnostics.n_chains * diagnostics.n_samples_per_chain
            ).toLocaleString()}
          />
        </div>

        <Separator />

        {/* Divergences */}
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <p className="text-sm font-medium">Divergent transitions</p>
            <Badge variant={hasDivergences ? "destructive" : "secondary"}>
              {diagnostics.n_divergences}
            </Badge>
          </div>
          <p className="text-xs text-muted-foreground">
            {hasDivergences
              ? "Divergences indicate the sampler had difficulty exploring the posterior. Results may be unreliable in some regions of parameter space."
              : "No divergences detected. The sampler explored the posterior without difficulty."}
          </p>
        </div>

        <Separator />

        {/* Rhat */}
        <div className="space-y-2">
          <p className="text-sm font-medium">Rhat (convergence)</p>
          {badRhat.length > 0 ? (
            <>
              <p className="text-xs text-muted-foreground">
                {badRhat.length} parameter{badRhat.length === 1 ? "" : "s"} with
                Rhat &gt; {RHAT_THRESHOLD}, suggesting incomplete convergence.
              </p>
              <div className="max-h-40 overflow-auto rounded-md border border-border">
                <table className="w-full text-sm" role="table">
                  <thead>
                    <tr className="border-b border-border bg-muted/50">
                      <th
                        className="px-3 py-1.5 text-left font-medium"
                        scope="col"
                      >
                        Parameter
                      </th>
                      <th
                        className="px-3 py-1.5 text-right font-medium"
                        scope="col"
                      >
                        Rhat
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {badRhat.map(([param, value]) => (
                      <tr key={param} className="border-b border-border last:border-0">
                        <td className="px-3 py-1.5 font-mono text-xs">
                          {param}
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono text-xs text-destructive">
                          {value.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <p className="text-xs text-muted-foreground">
              All parameters have Rhat &le; {RHAT_THRESHOLD}. Chains have
              converged.
            </p>
          )}
        </div>

        <Separator />

        {/* ESS */}
        <div className="space-y-2">
          <p className="text-sm font-medium">Effective sample size (ESS)</p>

          {lowEssBulk.length > 0 && (
            <div className="space-y-1">
              <p className="text-xs text-destructive">
                Bulk ESS: {lowEssBulk.length} parameter
                {lowEssBulk.length === 1 ? "" : "s"} below {ESS_LOW_THRESHOLD}
              </p>
              <div className="max-h-32 overflow-auto rounded-md border border-border">
                <table className="w-full text-sm" role="table">
                  <thead>
                    <tr className="border-b border-border bg-muted/50">
                      <th
                        className="px-3 py-1.5 text-left font-medium"
                        scope="col"
                      >
                        Parameter
                      </th>
                      <th
                        className="px-3 py-1.5 text-right font-medium"
                        scope="col"
                      >
                        Bulk ESS
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {lowEssBulk.map(([param, value]) => (
                      <tr key={param} className="border-b border-border last:border-0">
                        <td className="px-3 py-1.5 font-mono text-xs">
                          {param}
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono text-xs text-destructive">
                          {Math.round(value).toLocaleString()}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {lowEssTail.length > 0 && (
            <div className="space-y-1">
              <p className="text-xs text-destructive">
                Tail ESS: {lowEssTail.length} parameter
                {lowEssTail.length === 1 ? "" : "s"} below {ESS_LOW_THRESHOLD}
              </p>
              <div className="max-h-32 overflow-auto rounded-md border border-border">
                <table className="w-full text-sm" role="table">
                  <thead>
                    <tr className="border-b border-border bg-muted/50">
                      <th
                        className="px-3 py-1.5 text-left font-medium"
                        scope="col"
                      >
                        Parameter
                      </th>
                      <th
                        className="px-3 py-1.5 text-right font-medium"
                        scope="col"
                      >
                        Tail ESS
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {lowEssTail.map(([param, value]) => (
                      <tr key={param} className="border-b border-border last:border-0">
                        <td className="px-3 py-1.5 font-mono text-xs">
                          {param}
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono text-xs text-destructive">
                          {Math.round(value).toLocaleString()}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {lowEssBulk.length === 0 && lowEssTail.length === 0 && (
            <p className="text-xs text-muted-foreground">
              All parameters have bulk and tail ESS &ge; {ESS_LOW_THRESHOLD}.
              Posterior estimates are well-supported.
            </p>
          )}
        </div>

        {/* Backend warnings */}
        {diagnostics.warnings.length > 0 && (
          <>
            <Separator />
            <div className="space-y-2">
              <p className="text-sm font-medium">Additional warnings</p>
              {diagnostics.warnings.map((warning, i) => (
                <Alert key={i}>
                  <AlertDescription className="text-sm">
                    {warning}
                  </AlertDescription>
                </Alert>
              ))}
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}

/** Format fit time in seconds to a human-readable string. */
function formatFitTime(seconds: number): string {
  if (seconds < 60) {
    return `${seconds.toFixed(1)}s`;
  }
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = seconds % 60;
  return `${minutes}m ${remainingSeconds.toFixed(0)}s`;
}

/** Small stat display for the sampling configuration grid. */
function StatCell({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-border p-3">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="text-sm font-semibold tabular-nums">{value}</p>
    </div>
  );
}
