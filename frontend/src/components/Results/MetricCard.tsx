/**
 * Reusable metric display card for results components.
 *
 * Shows a label, a prominent value, and an optional detail line.
 * Used across ThresholdAnalysis, ComparisonView, and ObservationView.
 */
export function MetricCard({
  label,
  value,
  detail,
  highlight = false,
}: {
  label: string;
  value: string;
  detail?: string;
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
      <p className="text-sm font-semibold tabular-nums">{value}</p>
      {detail && (
        <p className="text-xs text-muted-foreground">{detail}</p>
      )}
    </div>
  );
}
