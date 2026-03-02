import { useRef, useEffect, useMemo } from "react";
import * as d3 from "d3";
import { styleAxis } from "@/utils/d3-helpers";
import { createChartTooltip } from "@/utils/d3-tooltip";
import { MetricCard } from "@/components/Results/MetricCard";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import type { ComparisonResponse } from "@/types";

interface ComparisonViewProps {
  /** Comparison data with metrics and per-method predictions. */
  comparison: ComparisonResponse;
}

const MARGIN = { top: 20, right: 20, bottom: 50, left: 55 };
const CHART_SIZE = 450;

/**
 * Side-by-side comparison of Full GP and HSGP predictions.
 *
 * Shows aggregate quality metrics (RMSE of posterior means, mean CI overlap,
 * mean absolute difference) and a scatter plot of GP posterior mean (x) vs
 * HSGP posterior mean (y) with a y=x reference line. Points close to the
 * diagonal indicate strong agreement between the two methods.
 */
export function ComparisonView({ comparison }: ComparisonViewProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  // Pair up GP and HSGP predictions by index for the scatter plot.
  // Combine train + test from both methods.
  const pairedData = useMemo(() => {
    const gpAll = [
      ...comparison.gp_predictions.train_predictions,
      ...comparison.gp_predictions.test_predictions,
    ];
    const hsgpAll = [
      ...comparison.hsgp_predictions.train_predictions,
      ...comparison.hsgp_predictions.test_predictions,
    ];

    const hsgpMap = new Map(hsgpAll.map((p) => [p.index, p]));

    return gpAll
      .map((gp) => {
        const hsgp = hsgpMap.get(gp.index);
        if (!hsgp) return null;
        return {
          index: gp.index,
          gp_mean: gp.posterior_mean,
          hsgp_mean: hsgp.posterior_mean,
        };
      })
      .filter(
        (d): d is { index: number; gp_mean: number; hsgp_mean: number } =>
          d !== null,
      );
  }, [comparison]);

  useEffect(() => {
    if (!svgRef.current || !containerRef.current || pairedData.length === 0) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const tooltip = createChartTooltip(containerRef.current);

    const innerSize = CHART_SIZE - MARGIN.left - MARGIN.right;
    const innerHeight = CHART_SIZE - MARGIN.top - MARGIN.bottom;

    const g = svg
      .attr("viewBox", `0 0 ${CHART_SIZE} ${CHART_SIZE}`)
      .attr("preserveAspectRatio", "xMidYMid meet")
      .append("g")
      .attr("transform", `translate(${MARGIN.left},${MARGIN.top})`);

    const x = d3.scaleLinear().domain([0, 1]).range([0, innerSize]);
    const y = d3.scaleLinear().domain([0, 1]).range([innerHeight, 0]);

    // y = x reference line
    g.append("line")
      .attr("x1", x(0))
      .attr("x2", x(1))
      .attr("y1", y(0))
      .attr("y2", y(1))
      .attr("stroke", "currentColor")
      .attr("stroke-dasharray", "6,4")
      .attr("stroke-opacity", 0.35);

    // Data points — D3 data-join with tooltip and hover
    type PairedDatum = { index: number; gp_mean: number; hsgp_mean: number };

    g.selectAll<SVGCircleElement, PairedDatum>(".comp-point")
      .data(pairedData, (d) => d.index)
      .join("circle")
      .attr("class", "comp-point")
      .attr("cx", (d) => x(d.gp_mean))
      .attr("cy", (d) => y(d.hsgp_mean))
      .attr("r", 3.5)
      .attr("fill", "var(--color-primary)")
      .attr("fill-opacity", 0.5)
      .attr("stroke", "var(--color-primary)")
      .attr("stroke-width", 0.5)
      .attr("stroke-opacity", 0.8)
      .style("cursor", "default")
      .on("mouseenter", (event: MouseEvent, d) => {
        const el = d3.select(event.currentTarget as SVGCircleElement);
        el.attr("r", 5.5).attr("fill-opacity", 0.9);
        const diff = Math.abs(d.gp_mean - d.hsgp_mean);
        tooltip.show(
          event,
          `<b>Obs #${d.index}</b><br/>` +
            `GP: ${d.gp_mean.toFixed(3)}<br/>` +
            `HSGP: ${d.hsgp_mean.toFixed(3)}<br/>` +
            `Diff: ${diff.toFixed(4)}`,
        );
      })
      .on("mousemove", (event: MouseEvent, d) => {
        const diff = Math.abs(d.gp_mean - d.hsgp_mean);
        tooltip.show(
          event,
          `<b>Obs #${d.index}</b><br/>` +
            `GP: ${d.gp_mean.toFixed(3)}<br/>` +
            `HSGP: ${d.hsgp_mean.toFixed(3)}<br/>` +
            `Diff: ${diff.toFixed(4)}`,
        );
      })
      .on("mouseleave", (event: MouseEvent) => {
        const el = d3.select(event.currentTarget as SVGCircleElement);
        el.attr("r", 3.5).attr("fill-opacity", 0.5);
        tooltip.hide();
      });

    // Axes
    const xAxisGroup = g
      .append("g")
      .attr("transform", `translate(0,${innerHeight})`)
      .call(
        d3
          .axisBottom(x)
          .ticks(10)
          .tickFormat((d) => d.toString()),
      );
    styleAxis(xAxisGroup);

    // X axis label
    g.append("text")
      .attr("x", innerSize / 2)
      .attr("y", innerHeight + 38)
      .attr("text-anchor", "middle")
      .attr("fill", "currentColor")
      .attr("font-size", "12px")
      .text("Full GP posterior mean");

    const yAxisGroup = g.append("g").call(
      d3
        .axisLeft(y)
        .ticks(10)
        .tickFormat((d) => d.toString()),
    );
    styleAxis(yAxisGroup);

    // Y axis label
    g.append("text")
      .attr("transform", "rotate(-90)")
      .attr("x", -innerHeight / 2)
      .attr("y", -40)
      .attr("text-anchor", "middle")
      .attr("fill", "currentColor")
      .attr("font-size", "12px")
      .text("HSGP posterior mean");

    return () => {
      tooltip.destroy();
    };
  }, [pairedData]);

  const { metrics } = comparison;

  return (
    <Card>
      <CardHeader>
        <CardTitle>Model Comparison: Full GP vs HSGP</CardTitle>
        <CardDescription>
          Side-by-side comparison of the exact full Gaussian Process and the
          Hilbert Space approximation (HSGP). High CI overlap and low RMSE
          indicate the approximation is trustworthy.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-5">
        {/* Summary metrics */}
        <div className="grid grid-cols-3 gap-3">
          <MetricCard
            label="RMSE (posterior means)"
            value={metrics.rmse_posterior_means.toFixed(4)}
            detail="Root mean squared error between full GP and HSGP posterior means"
          />
          <MetricCard
            label="Mean CI overlap"
            value={`${(metrics.mean_ci_overlap * 100).toFixed(1)}%`}
            detail="Average overlap between 95% credible intervals"
          />
          <MetricCard
            label="Mean absolute diff"
            value={metrics.mean_absolute_diff.toFixed(4)}
            detail="Average absolute difference in posterior means"
          />
        </div>

        <Separator />

        {/* Scatter plot */}
        <div>
          <p className="mb-2 text-sm font-medium">
            Prediction agreement scatter
          </p>
          <p className="mb-3 text-xs text-muted-foreground">
            Each point is one observation. Points on the dashed diagonal
            indicate perfect agreement between the two methods.
          </p>
          <div ref={containerRef} className="flex justify-center overflow-x-auto">
            <svg
              ref={svgRef}
              className="max-w-[450px]"
              style={{ width: "100%" }}
              role="img"
              aria-label={`Scatter plot comparing Full GP and HSGP posterior means for ${pairedData.length} observations`}
            />
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
