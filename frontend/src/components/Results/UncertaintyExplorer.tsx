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
import { Badge } from "@/components/ui/badge";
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
        header: "Index",
        cell: (info) => info.getValue(),
        size: 70,
      }),
      columnHelper.accessor("true_label", {
        header: "True label",
        cell: (info) => {
          const val = info.getValue();
          return val !== null ? val : "--";
        },
        size: 90,
      }),
      columnHelper.accessor("split", {
        header: "Split",
        cell: (info) => info.getValue(),
        size: 70,
      }),
      columnHelper.accessor("posterior_mean", {
        header: "Post. mean",
        cell: (info) => info.getValue().toFixed(4),
        size: 100,
      }),
      columnHelper.accessor("ci_95_lower", {
        header: "95% CI lower",
        cell: (info) => info.getValue().toFixed(4),
        size: 110,
      }),
      columnHelper.accessor("ci_95_upper", {
        header: "95% CI upper",
        cell: (info) => info.getValue().toFixed(4),
        size: 110,
      }),
      columnHelper.accessor("ci_width", {
        header: "CI width",
        cell: (info) => info.getValue().toFixed(4),
        size: 90,
      }),
      columnHelper.accessor("high_uncertainty", {
        header: "High unc.",
        cell: (info) =>
          info.getValue() ? (
            <Badge variant="destructive">Yes</Badge>
          ) : (
            <span className="text-muted-foreground">No</span>
          ),
        size: 90,
      }),
      columnHelper.accessor("boundary_straddle", {
        header: "Boundary",
        cell: (info) =>
          info.getValue() ? (
            <Badge variant="destructive">Yes</Badge>
          ) : (
            <span className="text-muted-foreground">No</span>
          ),
        size: 90,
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
    <Card>
      <CardHeader>
        <CardTitle>Uncertainty Explorer</CardTitle>
        <CardDescription>
          All observations ranked by prediction uncertainty. Click any column
          header to sort. Highlighted rows indicate high uncertainty or
          predictions that straddle the decision boundary.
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
  );
}
