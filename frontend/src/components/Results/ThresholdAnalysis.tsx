import { useState, useMemo } from "react";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import type { ObservationPrediction } from "@/types";

interface ThresholdAnalysisProps {
  /** All predictions (train + test combined). */
  predictions: ObservationPrediction[];
}

/**
 * Interactive threshold analysis for binary classification.
 *
 * A slider controls the decision threshold (default 0.5). For the chosen
 * threshold, the component shows how many observations are classified as
 * positive/negative, how many fall in the high-uncertainty zone (95% CI
 * straddles the threshold), and accuracy against true labels.
 */
export function ThresholdAnalysis({ predictions }: ThresholdAnalysisProps) {
  const [threshold, setThreshold] = useState(0.5);

  const metrics = useMemo(() => {
    let nPositive = 0;
    let nNegative = 0;
    let nUncertainZone = 0;
    let nCorrect = 0;
    let nWithLabels = 0;

    for (const p of predictions) {
      const predicted = p.posterior_mean >= threshold ? 1 : 0;

      if (predicted === 1) {
        nPositive++;
      } else {
        nNegative++;
      }

      // Check if 95% CI straddles the current threshold
      if (p.ci_95_lower <= threshold && p.ci_95_upper >= threshold) {
        nUncertainZone++;
      }

      if (p.true_label !== null) {
        nWithLabels++;
        if (predicted === p.true_label) {
          nCorrect++;
        }
      }
    }

    const accuracy = nWithLabels > 0 ? nCorrect / nWithLabels : null;

    return {
      nPositive,
      nNegative,
      nUncertainZone,
      nCorrect,
      nWithLabels,
      accuracy,
      total: predictions.length,
    };
  }, [predictions, threshold]);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Threshold Analysis</CardTitle>
        <CardDescription>
          Adjust the decision threshold and see how it affects classification
          outcomes. Observations whose 95% credible interval straddles the
          threshold are flagged as uncertain at that cutoff.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-5">
        {/* Threshold slider */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <Label htmlFor="threshold-slider">Decision threshold</Label>
            <span className="text-sm font-semibold tabular-nums">
              {threshold.toFixed(2)}
            </span>
          </div>
          <Slider
            id="threshold-slider"
            min={0}
            max={1}
            step={0.01}
            value={[threshold]}
            onValueChange={(v) => setThreshold(v[0])}
            aria-label="Decision threshold"
          />
          <div className="flex justify-between text-xs text-muted-foreground">
            <span>0.0</span>
            <span>0.5</span>
            <span>1.0</span>
          </div>
        </div>

        <Separator />

        {/* Summary cards */}
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <MetricCard
            label="Predicted positive"
            value={metrics.nPositive.toString()}
            detail={`${metrics.total > 0 ? ((metrics.nPositive / metrics.total) * 100).toFixed(1) : 0}%`}
          />
          <MetricCard
            label="Predicted negative"
            value={metrics.nNegative.toString()}
            detail={`${metrics.total > 0 ? ((metrics.nNegative / metrics.total) * 100).toFixed(1) : 0}%`}
          />
          <MetricCard
            label="Uncertain zone"
            value={metrics.nUncertainZone.toString()}
            detail={`${metrics.total > 0 ? ((metrics.nUncertainZone / metrics.total) * 100).toFixed(1) : 0}%`}
            highlight={metrics.nUncertainZone > 0}
          />
          <MetricCard
            label="Accuracy"
            value={
              metrics.accuracy !== null
                ? `${(metrics.accuracy * 100).toFixed(1)}%`
                : "N/A"
            }
            detail={
              metrics.nWithLabels > 0
                ? `${metrics.nCorrect}/${metrics.nWithLabels} correct`
                : "No labels available"
            }
          />
        </div>

        <Separator />

        {/* Explanation */}
        <p className="text-sm text-muted-foreground">
          At threshold {threshold.toFixed(2)},{" "}
          <strong>{metrics.nUncertainZone}</strong>{" "}
          {metrics.nUncertainZone === 1 ? "observation has a" : "observations have"}{" "}
          95% credible interval that spans the threshold, meaning the model
          cannot confidently assign{" "}
          {metrics.nUncertainZone === 1 ? "it" : "them"} to either class.
          These are candidates for human review or additional data collection.
        </p>
      </CardContent>
    </Card>
  );
}

/** Single metric card for the summary grid. */
function MetricCard({
  label,
  value,
  detail,
  highlight = false,
}: {
  label: string;
  value: string;
  detail: string;
  highlight?: boolean;
}) {
  return (
    <div
      className={`rounded-md border p-3 ${
        highlight
          ? "border-destructive/40 bg-destructive/5"
          : "border-border"
      }`}
    >
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="text-lg font-semibold tabular-nums">{value}</p>
      <p className="text-xs text-muted-foreground">{detail}</p>
    </div>
  );
}
