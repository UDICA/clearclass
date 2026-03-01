import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import type { UploadResponse } from "@/types";

interface DataSummaryProps {
  /** Upload response containing column analysis and dataset stats. */
  data: UploadResponse;
  /** Currently selected target column. */
  selectedTarget: string;
  /** Called when the user changes the target column selection. */
  onTargetChange: (column: string) => void;
}

/**
 * Displays the column analysis results from the upload step.
 *
 * Shows which columns were kept (numerical features) and which were
 * dropped (with reasons). Lets the user confirm or change the target
 * column via a dropdown. All interactive elements are keyboard-accessible
 * through standard shadcn/ui components.
 */
export function DataSummary({
  data,
  selectedTarget,
  onTargetChange,
}: DataSummaryProps) {
  const { columns, stats } = data;
  const classBalancePercent = (stats.class_balance * 100).toFixed(1);
  const minorityPercent = (
    Math.min(stats.class_balance, 1 - stats.class_balance) * 100
  ).toFixed(1);

  // The backend auto-detects the binary target column during upload.
  // We show it here for the user to confirm (not a multi-select).
  const targetOptions = [columns.target_column];

  return (
    <Card>
      <CardHeader>
        <CardTitle>Dataset Summary</CardTitle>
        <CardDescription>
          Review which columns were kept for modeling and confirm the target
          variable.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-5">
        {/* Stats overview */}
        <div className="grid grid-cols-3 gap-4">
          <StatCard label="Observations" value={stats.n_rows.toLocaleString()} />
          <StatCard label="Features" value={stats.n_features.toString()} />
          <StatCard
            label="Positive class"
            value={`${classBalancePercent}%`}
            detail={`Minority: ${minorityPercent}%`}
          />
        </div>

        <Separator />

        {/* Target column selector */}
        <div className="space-y-2">
          <Label htmlFor="target-column-select">Target column</Label>
          <Select value={selectedTarget} onValueChange={onTargetChange}>
            <SelectTrigger id="target-column-select" className="w-64">
              <SelectValue placeholder="Select target column" />
            </SelectTrigger>
            <SelectContent>
              {targetOptions.map((col) => (
                <SelectItem key={col} value={col}>
                  {col}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <p className="text-xs text-muted-foreground">
            Binary column used as the classification target (0/1).
          </p>
        </div>

        <Separator />

        {/* Kept columns */}
        <div className="space-y-2">
          <h4 className="text-sm font-medium">
            Kept columns{" "}
            <span className="text-muted-foreground font-normal">
              ({columns.kept_columns.length} numerical features)
            </span>
          </h4>
          <div className="flex flex-wrap gap-1.5">
            {columns.kept_columns.map((col) => (
              <Badge key={col} variant="secondary" className="font-mono text-xs">
                {col}
              </Badge>
            ))}
          </div>
        </div>

        {/* Dropped columns */}
        {columns.dropped_columns.length > 0 && (
          <div className="space-y-2">
            <h4 className="text-sm font-medium">
              Dropped columns{" "}
              <span className="text-muted-foreground font-normal">
                ({columns.dropped_columns.length})
              </span>
            </h4>
            <div className="space-y-1">
              {columns.dropped_columns.map((col) => (
                <div key={col} className="flex items-center gap-2 text-sm">
                  <Badge variant="outline" className="font-mono text-xs text-destructive border-destructive/30">
                    {col}
                  </Badge>
                  <span className="text-xs text-muted-foreground">
                    {columns.drop_reasons[col] ?? "Unknown reason"}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Warnings */}
        {columns.warnings.length > 0 && (
          <div className="space-y-2">
            {columns.warnings.map((warning, i) => (
              <Alert key={i}>
                <AlertDescription className="text-sm">
                  {warning}
                </AlertDescription>
              </Alert>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

/** Small stat display used in the overview grid. */
function StatCard({
  label,
  value,
  detail,
}: {
  label: string;
  value: string;
  detail?: string;
}) {
  return (
    <div className="rounded-md border border-border p-3">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="text-lg font-semibold tabular-nums">{value}</p>
      {detail && (
        <p className="text-xs text-muted-foreground">{detail}</p>
      )}
    </div>
  );
}
