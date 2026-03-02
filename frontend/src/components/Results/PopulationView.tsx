import { useState, useRef, useEffect, useMemo, useCallback } from "react";
import * as d3 from "d3";
import { styleAxis } from "@/utils/d3-helpers";
import { createChartTooltip } from "@/utils/d3-tooltip";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import type { ObservationPrediction } from "@/types";

/** Which observations to display. */
type SplitFilter = "all" | "train" | "test";

interface PopulationViewProps {
  /** Train-set predictions. */
  trainPredictions: ObservationPrediction[];
  /** Test-set predictions. */
  testPredictions: ObservationPrediction[];
  /** Callback to navigate to a specific observation's detail view. */
  onSelectObservation?: (index: number) => void;
}

const MARGIN = { top: 20, right: 20, bottom: 50, left: 55 };
const CHART_WIDTH = 800;
const CHART_HEIGHT = 400;

/**
 * Displays all observations as a scatter plot with error bars.
 *
 * Y axis: posterior mean for each observation.
 * X axis: observation index.
 * Error bars: 95% credible intervals.
 * Color: by true class (0 vs 1).
 * Horizontal reference line at the 0.5 decision boundary.
 */
export function PopulationView({
  trainPredictions,
  testPredictions,
  onSelectObservation,
}: PopulationViewProps) {
  const [filter, setFilter] = useState<SplitFilter>("all");
  const [isZoomed, setIsZoomed] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const zoomRef = useRef<d3.ZoomBehavior<SVGSVGElement, unknown> | null>(null);

  const resetZoom = useCallback(() => {
    if (!svgRef.current || !zoomRef.current) return;
    const svg = d3.select<SVGSVGElement, unknown>(svgRef.current);
    svg.transition().duration(300).call(zoomRef.current.transform, d3.zoomIdentity);
  }, []);

  const filteredData = useMemo(() => {
    switch (filter) {
      case "train":
        return trainPredictions;
      case "test":
        return testPredictions;
      default:
        return [...trainPredictions, ...testPredictions];
    }
  }, [trainPredictions, testPredictions, filter]);

  useEffect(() => {
    if (!svgRef.current || !containerRef.current) return;

    const svg = d3.select<SVGSVGElement, unknown>(svgRef.current);
    svg.selectAll("*").remove();

    const tooltip = createChartTooltip(containerRef.current);

    const innerWidth = CHART_WIDTH - MARGIN.left - MARGIN.right;
    const innerHeight = CHART_HEIGHT - MARGIN.top - MARGIN.bottom;

    svg
      .attr("viewBox", `0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`)
      .attr("preserveAspectRatio", "xMidYMid meet");

    const g = svg
      .append("g")
      .attr("transform", `translate(${MARGIN.left},${MARGIN.top})`);

    if (filteredData.length === 0) {
      g.append("text")
        .attr("x", innerWidth / 2)
        .attr("y", innerHeight / 2)
        .attr("text-anchor", "middle")
        .attr("fill", "currentColor")
        .attr("font-size", "14px")
        .text("No observations to display.");
      return () => { tooltip.destroy(); };
    }

    // Scales
    const xExtent = d3.extent(filteredData, (d) => d.index) as [
      number,
      number,
    ];
    const x = d3
      .scaleLinear()
      .domain([xExtent[0] - 0.5, xExtent[1] + 0.5])
      .range([0, innerWidth]);

    const y = d3.scaleLinear().domain([0, 1]).range([innerHeight, 0]);

    // Color by true class
    const colorClass0 = "var(--color-chart-1, #3b82f6)";
    const colorClass1 = "var(--color-chart-2, #ef4444)";

    // Decision boundary
    g.append("line")
      .attr("x1", 0)
      .attr("x2", innerWidth)
      .attr("y1", y(0.5))
      .attr("y2", y(0.5))
      .attr("stroke", "currentColor")
      .attr("stroke-dasharray", "6,4")
      .attr("stroke-opacity", 0.4);

    g.append("text")
      .attr("x", innerWidth - 4)
      .attr("y", y(0.5) - 6)
      .attr("text-anchor", "end")
      .attr("fill", "currentColor")
      .attr("font-size", "11px")
      .attr("opacity", 0.5)
      .text("0.5 boundary");

    // Error bars (95% CI) — data-join
    g.selectAll<SVGLineElement, ObservationPrediction>(".error-bar")
      .data(filteredData, (d) => d.index)
      .join("line")
      .attr("class", "error-bar")
      .attr("x1", (d) => x(d.index))
      .attr("x2", (d) => x(d.index))
      .attr("y1", (d) => y(d.ci_95_lower))
      .attr("y2", (d) => y(d.ci_95_upper))
      .attr("stroke", (d) =>
        d.true_label === 1 ? colorClass1 : colorClass0,
      )
      .attr("stroke-width", 1)
      .attr("stroke-opacity", 0.35);

    // Points (posterior mean) — data-join with click navigation and tooltip
    g.selectAll<SVGCircleElement, ObservationPrediction>(".point")
      .data(filteredData, (d) => d.index)
      .join("circle")
      .attr("class", "point")
      .attr("cx", (d) => x(d.index))
      .attr("cy", (d) => y(d.posterior_mean))
      .attr("r", 3)
      .attr("fill", (d) =>
        d.true_label === 1 ? colorClass1 : colorClass0,
      )
      .attr("fill-opacity", 0.7)
      .attr("stroke", (d) =>
        d.true_label === 1 ? colorClass1 : colorClass0,
      )
      .attr("stroke-width", 0.5)
      .style("cursor", onSelectObservation ? "pointer" : "default")
      .on("click", (_event, d) => {
        onSelectObservation?.(d.index);
      })
      .on("mouseenter", (event: MouseEvent, d) => {
        const el = d3.select(event.currentTarget as SVGCircleElement);
        el.attr("r", 5).attr("fill-opacity", 1);
        const trueLabel = d.true_label !== null ? d.true_label : "N/A";
        tooltip.show(
          event,
          `<b>Obs #${d.index}</b><br/>` +
            `Mean: ${d.posterior_mean.toFixed(3)}<br/>` +
            `95% CI: [${d.ci_95_lower.toFixed(3)}, ${d.ci_95_upper.toFixed(3)}]<br/>` +
            `True: ${trueLabel} | ${d.split}`,
        );
      })
      .on("mousemove", (event: MouseEvent, d) => {
        const trueLabel = d.true_label !== null ? d.true_label : "N/A";
        tooltip.show(
          event,
          `<b>Obs #${d.index}</b><br/>` +
            `Mean: ${d.posterior_mean.toFixed(3)}<br/>` +
            `95% CI: [${d.ci_95_lower.toFixed(3)}, ${d.ci_95_upper.toFixed(3)}]<br/>` +
            `True: ${trueLabel} | ${d.split}`,
        );
      })
      .on("mouseleave", (event: MouseEvent) => {
        const el = d3.select(event.currentTarget as SVGCircleElement);
        el.attr("r", 3).attr("fill-opacity", 0.7);
        tooltip.hide();
      });

    // Axes
    const xAxisGroup = g
      .append("g")
      .attr("transform", `translate(0,${innerHeight})`)
      .call(d3.axisBottom(x).ticks(Math.min(filteredData.length, 20)));
    styleAxis(xAxisGroup);

    // X axis label
    g.append("text")
      .attr("x", innerWidth / 2)
      .attr("y", innerHeight + 38)
      .attr("text-anchor", "middle")
      .attr("fill", "currentColor")
      .attr("font-size", "12px")
      .text("Observation (CSV row number)");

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
      .text("Posterior mean P(y=1|x)");

    // Legend
    const legendX = innerWidth - 140;
    const legendY = 0;

    g.append("circle")
      .attr("cx", legendX)
      .attr("cy", legendY)
      .attr("r", 4)
      .attr("fill", colorClass0);
    g.append("text")
      .attr("x", legendX + 10)
      .attr("y", legendY + 4)
      .attr("fill", "currentColor")
      .attr("font-size", "11px")
      .text("Class 0");

    g.append("circle")
      .attr("cx", legendX)
      .attr("cy", legendY + 18)
      .attr("r", 4)
      .attr("fill", colorClass1);
    g.append("text")
      .attr("x", legendX + 10)
      .attr("y", legendY + 22)
      .attr("fill", "currentColor")
      .attr("font-size", "11px")
      .text("Class 1");

    // Zoom (Ctrl+scroll only to avoid hijacking normal page scroll)
    const zoom = d3
      .zoom<SVGSVGElement, unknown>()
      .scaleExtent([1, 10])
      .filter((event: Event) => {
        if (event.type === "wheel") return (event as WheelEvent).ctrlKey;
        return true;
      })
      .on("zoom", (event) => {
        g.attr("transform", `translate(${MARGIN.left},${MARGIN.top}) ${event.transform.toString()}`);
        const t = event.transform as d3.ZoomTransform;
        setIsZoomed(t.k !== 1 || t.x !== 0 || t.y !== 0);
      });

    svg.call(zoom);
    zoomRef.current = zoom;

    // Reset zoom state when data changes
    setIsZoomed(false);

    return () => {
      tooltip.destroy();
    };
  }, [filteredData, onSelectObservation]);

  return (
    <Card>
      <CardHeader>
        <div className="flex items-start justify-between gap-4">
          <div>
            <CardTitle>Population View</CardTitle>
            <CardDescription>
              All observations plotted by posterior mean with 95% credible
              intervals. Colored by true class.
            </CardDescription>
          </div>
          {/* Split filter toggle */}
          <div
            className="flex gap-1"
            role="group"
            aria-label="Filter by data split"
          >
            {(["all", "train", "test"] as const).map((f) => (
              <Button
                key={f}
                variant={filter === f ? "default" : "outline"}
                size="sm"
                onClick={() => setFilter(f)}
                aria-pressed={filter === f}
              >
                {f.charAt(0).toUpperCase() + f.slice(1)}
              </Button>
            ))}
          </div>
        </div>
      </CardHeader>
      <CardContent>
        {isZoomed && (
          <div className="mb-2 flex justify-end">
            <Button variant="outline" size="sm" onClick={resetZoom}>
              Reset zoom
            </Button>
          </div>
        )}
        <div ref={containerRef} className="w-full overflow-x-auto">
          <svg
            ref={svgRef}
            className="w-full"
            role="img"
            aria-label={`Population scatter plot showing ${filteredData.length} observations with posterior means and 95% credible intervals`}
          />
        </div>
        {filteredData.length > 0 && (
          <p className="mt-1 text-xs text-muted-foreground">
            Ctrl + scroll to zoom. Click a point to view its detail.
          </p>
        )}
      </CardContent>
    </Card>
  );
}
