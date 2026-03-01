import { useState, useCallback } from "react";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Separator } from "@/components/ui/separator";
import type { FitMethod, FitRequest, DatasetStats } from "@/types";

interface ConfigPanelProps {
  /** Dataset ID from the upload response. */
  datasetId: string;
  /** Selected target column name. */
  targetColumn: string;
  /** Dataset stats — used to determine HSGP threshold and comparison eligibility. */
  stats: DatasetStats;
  /** Called when the user starts fitting. */
  onStartFitting: (config: FitRequest) => void;
  /** Whether a fitting job is currently starting. */
  isSubmitting: boolean;
}

/** N < this threshold allows full GP and comparison mode. */
const HSGP_THRESHOLD = 1000;

const METHOD_INFO: Record<FitMethod, { label: string; description: string }> = {
  auto: {
    label: "Auto (recommended)",
    description:
      "Full GP for small datasets (< 1,000 rows), HSGP for larger ones. Best choice for most cases.",
  },
  full: {
    label: "Full GP",
    description:
      "Exact Bayesian inference with full covariance matrix. Gold standard accuracy, but O(N\u00B3) cost limits it to small datasets.",
  },
  hsgp: {
    label: "HSGP",
    description:
      "Hilbert Space approximate GP. Same model, dramatically faster. Use for large datasets or quick iterations.",
  },
};

/**
 * Model configuration form for setting up a fitting job.
 *
 * All form controls use shadcn/ui components which are keyboard-accessible
 * by default (Tab to navigate, Enter/Space to activate, arrow keys within
 * select/slider).
 */
export function ConfigPanel({
  datasetId,
  targetColumn,
  stats,
  onStartFitting,
  isSubmitting,
}: ConfigPanelProps) {
  const [method, setMethod] = useState<FitMethod>("auto");
  const [trainSplit, setTrainSplit] = useState(0.8);
  const [comparisonMode, setComparisonMode] = useState(false);

  const isSmallDataset = stats.n_rows < HSGP_THRESHOLD;
  const canCompare = isSmallDataset;

  // Full GP is only available for small datasets
  const isFullGPDisabled = !isSmallDataset;

  const handleMethodChange = useCallback(
    (value: string) => {
      const newMethod = value as FitMethod;
      setMethod(newMethod);
      // Disable comparison if switching away from a method that supports it,
      // or if the dataset is too large.
      if (!canCompare) {
        setComparisonMode(false);
      }
    },
    [canCompare],
  );

  const handleSubmit = useCallback(() => {
    onStartFitting({
      dataset_id: datasetId,
      target_column: targetColumn,
      method,
      comparison_mode: comparisonMode,
      train_split: trainSplit,
    });
  }, [datasetId, targetColumn, method, comparisonMode, trainSplit, onStartFitting]);

  const trainRows = Math.round(stats.n_rows * trainSplit);
  const testRows = stats.n_rows - trainRows;

  return (
    <Card>
      <CardHeader>
        <CardTitle>Model Configuration</CardTitle>
        <CardDescription>
          Choose the fitting method and parameters before running inference.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-6">
        {/* Method selection */}
        <div className="space-y-2">
          <Label htmlFor="method-select">Fitting method</Label>
          <Select
            value={method}
            onValueChange={handleMethodChange}
          >
            <SelectTrigger id="method-select" className="w-72">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="auto">
                {METHOD_INFO.auto.label}
              </SelectItem>
              <SelectItem value="full" disabled={isFullGPDisabled}>
                {METHOD_INFO.full.label}
                {isFullGPDisabled ? " (N \u2265 1,000)" : ""}
              </SelectItem>
              <SelectItem value="hsgp">
                {METHOD_INFO.hsgp.label}
              </SelectItem>
            </SelectContent>
          </Select>
          <p className="text-xs text-muted-foreground">
            {METHOD_INFO[method].description}
          </p>
        </div>

        <Separator />

        {/* Train/test split slider */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <Label htmlFor="split-slider">Train / test split</Label>
            <span className="text-sm tabular-nums text-muted-foreground">
              {(trainSplit * 100).toFixed(0)}% / {((1 - trainSplit) * 100).toFixed(0)}%
            </span>
          </div>
          <Slider
            id="split-slider"
            min={60}
            max={90}
            step={5}
            value={[trainSplit * 100]}
            onValueChange={(values) => setTrainSplit(values[0] / 100)}
            aria-label={`Train split: ${(trainSplit * 100).toFixed(0)} percent`}
          />
          <p className="text-xs text-muted-foreground">
            {trainRows.toLocaleString()} train / {testRows.toLocaleString()} test observations.
            Stratified on the target variable.
          </p>
        </div>

        <Separator />

        {/* Comparison mode toggle */}
        <div className="flex items-center justify-between">
          <div className="space-y-1">
            <Label htmlFor="comparison-toggle">Comparison mode</Label>
            <p className="text-xs text-muted-foreground">
              {canCompare
                ? "Run both Full GP and HSGP side-by-side to validate the approximation."
                : "Only available for datasets under 1,000 rows."}
            </p>
          </div>
          <Switch
            id="comparison-toggle"
            checked={comparisonMode}
            onCheckedChange={setComparisonMode}
            disabled={!canCompare}
            aria-label="Enable comparison mode"
          />
        </div>

        <Separator />

        {/* Submit button */}
        <div className="flex justify-end">
          <Button
            size="lg"
            onClick={handleSubmit}
            disabled={isSubmitting}
            aria-label="Start model fitting"
          >
            {isSubmitting ? "Starting..." : "Start Fitting"}
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}
