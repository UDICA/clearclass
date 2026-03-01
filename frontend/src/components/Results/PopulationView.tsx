import { useState, useRef, useEffect, useMemo } from "react";
import * as d3 from "d3";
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
}: PopulationViewProps) {
  const [filter, setFilter] = useState<SplitFilter>("all");
  const svgRef = useRef<SVGSVGElement>(null);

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
    if (!svgRef.current) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const innerWidth = CHART_WIDTH - MARGIN.left - MARGIN.right;
    const innerHeight = CHART_HEIGHT - MARGIN.top - MARGIN.bottom;

    const g = svg
      .attr("viewBox", `0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`)
      .attr("preserveAspectRatio", "xMidYMid meet")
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
      return;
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

    // Error bars (95% CI)
    filteredData.forEach((d) => {
      const color =
        d.true_label === 1 ? colorClass1 : colorClass0;

      g.append("line")
        .attr("x1", x(d.index))
        .attr("x2", x(d.index))
        .attr("y1", y(d.ci_95_lower))
        .attr("y2", y(d.ci_95_upper))
        .attr("stroke", color)
        .attr("stroke-width", 1)
        .attr("stroke-opacity", 0.35);
    });

    // Points (posterior mean)
    filteredData.forEach((d) => {
      const color =
        d.true_label === 1 ? colorClass1 : colorClass0;

      g.append("circle")
        .attr("cx", x(d.index))
        .attr("cy", y(d.posterior_mean))
        .attr("r", 3)
        .attr("fill", color)
        .attr("fill-opacity", 0.7)
        .attr("stroke", color)
        .attr("stroke-width", 0.5);
    });

    // Axes
    g.append("g")
      .attr("transform", `translate(0,${innerHeight})`)
      .call(d3.axisBottom(x).ticks(Math.min(filteredData.length, 20)))
      .call((axis) =>
        axis
          .select(".domain")
          .attr("stroke", "currentColor")
          .attr("stroke-opacity", 0.3),
      )
      .call((axis) =>
        axis
          .selectAll(".tick line")
          .attr("stroke", "currentColor")
          .attr("stroke-opacity", 0.3),
      )
      .call((axis) =>
        axis
          .selectAll(".tick text")
          .attr("fill", "currentColor")
          .attr("font-size", "11px"),
      );

    // X axis label
    g.append("text")
      .attr("x", innerWidth / 2)
      .attr("y", innerHeight + 38)
      .attr("text-anchor", "middle")
      .attr("fill", "currentColor")
      .attr("font-size", "12px")
      .text("Observation index");

    g.append("g")
      .call(
        d3
          .axisLeft(y)
          .ticks(10)
          .tickFormat((d) => d.toString()),
      )
      .call((axis) =>
        axis
          .select(".domain")
          .attr("stroke", "currentColor")
          .attr("stroke-opacity", 0.3),
      )
      .call((axis) =>
        axis
          .selectAll(".tick line")
          .attr("stroke", "currentColor")
          .attr("stroke-opacity", 0.3),
      )
      .call((axis) =>
        axis
          .selectAll(".tick text")
          .attr("fill", "currentColor")
          .attr("font-size", "11px"),
      );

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
  }, [filteredData]);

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
        <div className="w-full overflow-x-auto">
          <svg
            ref={svgRef}
            className="w-full"
            role="img"
            aria-label={`Population scatter plot showing ${filteredData.length} observations with posterior means and 95% credible intervals`}
          />
        </div>
      </CardContent>
    </Card>
  );
}
