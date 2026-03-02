import { useMemo, useState } from "react";
import {
  useReactTable,
  getCoreRowModel,
  getSortedRowModel,
  createColumnHelper,
  flexRender,
  type SortingState,
} from "@tanstack/react-table";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { Badge } from "@/components/ui/badge";
import { Info } from "lucide-react";
import type { ObservationPrediction } from "@/types";

interface UncertaintyExplorerProps {
  /** All predictions (train + test combined). */
  predictions: ObservationPrediction[];
  /** Callback to navigate to a specific observation's detail view. */
  onSelectObservation?: (index: number) => void;
}

/** Row data with computed CI width for sorting. */
interface UncertaintyRow extends ObservationPrediction {
  ci_width: number;
}

const columnHelper = createColumnHelper<UncertaintyRow>();

/** Descriptions shown in info-icon tooltips on column headers. */
const COLUMN_DESCRIPTIONS: Record<string, string> = {
  index:
    "Original row number from the uploaded CSV file (zero-indexed).",
  true_label:
    "Actual class label (0 or 1) from the dataset.",
  split:
    "Whether this observation was in the training set or held out for testing.",
  posterior_mean:
    "Average of the posterior predictive distribution P(y=1|x). The model's best point estimate.",
  ci_95_lower:
    "Lower bound of the 95% credible interval.",
  ci_95_upper:
    "Upper bound of the 95% credible interval.",
  ci_width:
    "Width of the 95% credible interval (upper \u2212 lower). Wider = more uncertainty.",
  high_uncertainty:
    "Flagged when 95% CI width exceeds 0.4.",
  boundary_straddle:
    "Flagged when 95% CI straddles the 0.5 decision boundary.",
};

/** Column header text with an info-icon tooltip explaining the column. */
function ColumnHeader({ label, columnId }: { label: string; columnId: string }) {
  const description = COLUMN_DESCRIPTIONS[columnId];
  if (!description) return <>{label}</>;

  return (
    <span className="inline-flex items-center gap-1">
      {label}
      <Tooltip>
        <TooltipTrigger asChild>
          <Info
            className="inline-block h-3.5 w-3.5 shrink-0 text-muted-foreground"
            aria-label={`Info: ${label}`}
          />
        </TooltipTrigger>
        <TooltipContent side="top" className="max-w-[240px]">
          {description}
        </TooltipContent>
      </Tooltip>
    </span>
  );
}

/**
 * Sortable data table ranking observations by uncertainty.
 *
 * Shows all observations with their posterior summaries, credible intervals,
 * and flags. Default sort: widest 95% CI first. Users can sort by any column.
 * High-uncertainty and boundary-straddle rows are visually highlighted.
 */
export function UncertaintyExplorer({
  predictions,
  onSelectObservation,
}: UncertaintyExplorerProps) {
  const [sorting, setSorting] = useState<SortingState>([
    { id: "ci_width", desc: true },
  ]);

  const data = useMemo<UncertaintyRow[]>(
    () =>
      predictions.map((p) => ({
        ...p,
        ci_width: p.ci_95_upper - p.ci_95_lower,
      })),
    [predictions],
  );

  const columns = useMemo(
    () => [
      columnHelper.accessor("index", {
        header: () => <ColumnHeader label="Index" columnId="index" />,
        cell: (info) => info.getValue(),
        size: 70,
      }),
      columnHelper.accessor("true_label", {
        header: () => <ColumnHeader label="True label" columnId="true_label" />,
        cell: (info) => {
          const val = info.getValue();
          return val !== null ? val : "--";
        },
        size: 90,
      }),
      columnHelper.accessor("split", {
        header: () => <ColumnHeader label="Split" columnId="split" />,
        cell: (info) => info.getValue(),
        size: 70,
      }),
      columnHelper.accessor("posterior_mean", {
        header: () => <ColumnHeader label="Post. mean" columnId="posterior_mean" />,
        cell: (info) => info.getValue().toFixed(4),
        size: 110,
      }),
      columnHelper.accessor("ci_95_lower", {
        header: () => <ColumnHeader label="95% CI lower" columnId="ci_95_lower" />,
        cell: (info) => info.getValue().toFixed(4),
        size: 120,
      }),
      columnHelper.accessor("ci_95_upper", {
        header: () => <ColumnHeader label="95% CI upper" columnId="ci_95_upper" />,
        cell: (info) => info.getValue().toFixed(4),
        size: 120,
      }),
      columnHelper.accessor("ci_width", {
        header: () => <ColumnHeader label="CI width" columnId="ci_width" />,
        cell: (info) => info.getValue().toFixed(4),
        size: 100,
      }),
      columnHelper.accessor("high_uncertainty", {
        header: () => <ColumnHeader label="High unc." columnId="high_uncertainty" />,
        cell: (info) =>
          info.getValue() ? (
            <Badge variant="destructive">Yes</Badge>
          ) : (
            <span className="text-muted-foreground">No</span>
          ),
        size: 100,
      }),
      columnHelper.accessor("boundary_straddle", {
        header: () => <ColumnHeader label="Boundary" columnId="boundary_straddle" />,
        cell: (info) =>
          info.getValue() ? (
            <Badge variant="destructive">Yes</Badge>
          ) : (
            <span className="text-muted-foreground">No</span>
          ),
        size: 100,
      }),
    ],
    [],
  );

  const table = useReactTable({
    data,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });

  return (
    <TooltipProvider>
    <Card>
      <CardHeader>
        <CardTitle>Uncertainty Explorer</CardTitle>
        <CardDescription>
          All observations ranked by prediction uncertainty. Index corresponds
          to the original row number in your CSV. Click any column header to
          sort. Hover the info icons for column explanations.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <div className="max-h-[600px] overflow-auto rounded-md border border-border">
          <table className="w-full text-sm" role="table">
            <thead className="sticky top-0 z-10 bg-muted/80 backdrop-blur-sm">
              {table.getHeaderGroups().map((headerGroup) => (
                <tr
                  key={headerGroup.id}
                  className="border-b border-border"
                >
                  {headerGroup.headers.map((header) => (
                    <th
                      key={header.id}
                      scope="col"
                      className="cursor-pointer select-none px-3 py-2 text-left font-medium"
                      style={{ width: header.getSize() }}
                      onClick={header.column.getToggleSortingHandler()}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          header.column.toggleSorting();
                        }
                      }}
                      tabIndex={0}
                      role="columnheader"
                      aria-sort={
                        header.column.getIsSorted() === "asc"
                          ? "ascending"
                          : header.column.getIsSorted() === "desc"
                            ? "descending"
                            : "none"
                      }
                    >
                      <span className="flex items-center gap-1">
                        {flexRender(
                          header.column.columnDef.header,
                          header.getContext(),
                        )}
                        {header.column.getIsSorted() === "asc" && " ^"}
                        {header.column.getIsSorted() === "desc" && " v"}
                      </span>
                    </th>
                  ))}
                </tr>
              ))}
            </thead>
            <tbody>
              {table.getRowModel().rows.map((row) => {
                const isHighlighted =
                  row.original.high_uncertainty ||
                  row.original.boundary_straddle;
                return (
                  <tr
                    key={row.id}
                    className={`border-b border-border last:border-0 ${
                      isHighlighted
                        ? "bg-destructive/5"
                        : "hover:bg-muted/30"
                    } ${onSelectObservation ? "cursor-pointer" : ""}`}
                    onClick={() =>
                      onSelectObservation?.(row.original.index)
                    }
                    onKeyDown={(e) => {
                      if (
                        onSelectObservation &&
                        (e.key === "Enter" || e.key === " ")
                      ) {
                        e.preventDefault();
                        onSelectObservation(row.original.index);
                      }
                    }}
                    tabIndex={onSelectObservation ? 0 : undefined}
                    role={onSelectObservation ? "button" : undefined}
                    aria-label={
                      onSelectObservation
                        ? `View observation #${row.original.index}`
                        : undefined
                    }
                  >
                    {row.getVisibleCells().map((cell) => (
                      <td
                        key={cell.id}
                        className="px-3 py-2 tabular-nums"
                      >
                        {flexRender(
                          cell.column.columnDef.cell,
                          cell.getContext(),
                        )}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="mt-2 text-xs text-muted-foreground">
          {data.length} observations total.{" "}
          {data.filter((d) => d.high_uncertainty).length} high-uncertainty,{" "}
          {data.filter((d) => d.boundary_straddle).length} boundary-straddling.
        </p>
      </CardContent>
    </Card>
    </TooltipProvider>
  );
}
