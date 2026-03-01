import { useState, useRef, useEffect, useMemo } from "react";
import * as d3 from "d3";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import type { ObservationPrediction } from "@/types";

interface ObservationViewProps {
  /** All predictions (train + test combined). */
  predictions: ObservationPrediction[];
}

/** Margin configuration for the D3 chart. */
const MARGIN = { top: 20, right: 30, bottom: 40, left: 50 };
const CHART_WIDTH = 600;
const CHART_HEIGHT = 280;

/**
 * Displays the posterior predictive distribution for a single observation.
 *
 * Users select an observation via a dropdown, and the component renders
 * a horizontal interval chart over [0,1] showing the 50%, 80%, and 95%
 * credible intervals, posterior mean, median, and the 0.5 decision boundary.
 */
export function ObservationView({ predictions }: ObservationViewProps) {
  const [selectedIndex, setSelectedIndex] = useState<number>(
    predictions.length > 0 ? predictions[0].index : 0,
  );
  const svgRef = useRef<SVGSVGElement>(null);

  const observation = useMemo(
    () => predictions.find((p) => p.index === selectedIndex) ?? null,
    [predictions, selectedIndex],
  );

  // Render D3 chart whenever the selected observation changes
  useEffect(() => {
    if (!svgRef.current || !observation) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const innerWidth = CHART_WIDTH - MARGIN.left - MARGIN.right;
    const innerHeight = CHART_HEIGHT - MARGIN.top - MARGIN.bottom;

    const g = svg
      .attr("viewBox", `0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`)
      .attr("preserveAspectRatio", "xMidYMid meet")
      .append("g")
      .attr("transform", `translate(${MARGIN.left},${MARGIN.top})`);

    // X scale: probability [0, 1]
    const x = d3.scaleLinear().domain([0, 1]).range([0, innerWidth]);

    // Y position: center the interval display
    const centerY = innerHeight / 2;

    // Draw decision boundary at 0.5
    g.append("line")
      .attr("x1", x(0.5))
      .attr("x2", x(0.5))
      .attr("y1", 0)
      .attr("y2", innerHeight)
      .attr("stroke", "currentColor")
      .attr("stroke-dasharray", "4,4")
      .attr("stroke-opacity", 0.4);

    g.append("text")
      .attr("x", x(0.5))
      .attr("y", -6)
      .attr("text-anchor", "middle")
      .attr("fill", "currentColor")
      .attr("font-size", "11px")
      .attr("opacity", 0.6)
      .text("0.5 boundary");

    // 95% CI — widest, lightest
    g.append("rect")
      .attr("x", x(observation.ci_95_lower))
      .attr("y", centerY - 30)
      .attr("width", x(observation.ci_95_upper) - x(observation.ci_95_lower))
      .attr("height", 60)
      .attr("fill", "var(--color-primary)")
      .attr("opacity", 0.15)
      .attr("rx", 4);

    // 80% CI
    g.append("rect")
      .attr("x", x(observation.ci_80_lower))
      .attr("y", centerY - 22)
      .attr("width", x(observation.ci_80_upper) - x(observation.ci_80_lower))
      .attr("height", 44)
      .attr("fill", "var(--color-primary)")
      .attr("opacity", 0.25)
      .attr("rx", 3);

    // 50% CI — narrowest, darkest
    g.append("rect")
      .attr("x", x(observation.ci_50_lower))
      .attr("y", centerY - 14)
      .attr("width", x(observation.ci_50_upper) - x(observation.ci_50_lower))
      .attr("height", 28)
      .attr("fill", "var(--color-primary)")
      .attr("opacity", 0.4)
      .attr("rx", 2);

    // Posterior median — vertical line
    g.append("line")
      .attr("x1", x(observation.posterior_median))
      .attr("x2", x(observation.posterior_median))
      .attr("y1", centerY - 34)
      .attr("y2", centerY + 34)
      .attr("stroke", "var(--color-primary)")
      .attr("stroke-width", 1.5)
      .attr("stroke-dasharray", "3,3");

    // Posterior mean — solid dot
    g.append("circle")
      .attr("cx", x(observation.posterior_mean))
      .attr("cy", centerY)
      .attr("r", 6)
      .attr("fill", "var(--color-primary)")
      .attr("stroke", "white")
      .attr("stroke-width", 2);

    // Legend items below the chart area
    const legendY = innerHeight + 28;

    const legendItems = [
      { label: "95% CI", opacity: 0.15 },
      { label: "80% CI", opacity: 0.25 },
      { label: "50% CI", opacity: 0.4 },
    ];

    legendItems.forEach((item, i) => {
      const lx = i * 100;

      g.append("rect")
        .attr("x", lx)
        .attr("y", legendY - 6)
        .attr("width", 14)
        .attr("height", 10)
        .attr("fill", "var(--color-primary)")
        .attr("opacity", item.opacity)
        .attr("rx", 2);

      g.append("text")
        .attr("x", lx + 18)
        .attr("y", legendY + 3)
        .attr("fill", "currentColor")
        .attr("font-size", "11px")
        .text(item.label);
    });

    // Mean dot legend
    g.append("circle")
      .attr("cx", 307)
      .attr("cy", legendY)
      .attr("r", 4)
      .attr("fill", "var(--color-primary)");

    g.append("text")
      .attr("x", 315)
      .attr("y", legendY + 3)
      .attr("fill", "currentColor")
      .attr("font-size", "11px")
      .text("Mean");

    // Median line legend
    g.append("line")
      .attr("x1", 360)
      .attr("x2", 374)
      .attr("y1", legendY)
      .attr("y2", legendY)
      .attr("stroke", "var(--color-primary)")
      .attr("stroke-width", 1.5)
      .attr("stroke-dasharray", "3,3");

    g.append("text")
      .attr("x", 378)
      .attr("y", legendY + 3)
      .attr("fill", "currentColor")
      .attr("font-size", "11px")
      .text("Median");

    // X axis
    g.append("g")
      .attr("transform", `translate(0,${innerHeight})`)
      .call(
        d3
          .axisBottom(x)
          .ticks(10)
          .tickFormat((d) => d.toString()),
      )
      .call((axis) => axis.select(".domain").attr("stroke", "currentColor").attr("stroke-opacity", 0.3))
      .call((axis) => axis.selectAll(".tick line").attr("stroke", "currentColor").attr("stroke-opacity", 0.3))
      .call((axis) => axis.selectAll(".tick text").attr("fill", "currentColor").attr("font-size", "11px"));

    // X axis label
    g.append("text")
      .attr("x", innerWidth / 2)
      .attr("y", innerHeight + 14)
      .attr("text-anchor", "middle")
      .attr("fill", "currentColor")
      .attr("font-size", "12px")
      .text("P(y = 1 | x)");
  }, [observation]);

  if (predictions.length === 0) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Observation View</CardTitle>
          <CardDescription>No predictions available.</CardDescription>
        </CardHeader>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Observation View</CardTitle>
        <CardDescription>
          Select an observation to view its posterior predictive distribution.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Observation selector */}
        <div className="flex items-center gap-3">
          <label
            htmlFor="observation-select"
            className="text-sm font-medium whitespace-nowrap"
          >
            Observation
          </label>
          <Select
            value={selectedIndex.toString()}
            onValueChange={(v) => setSelectedIndex(Number(v))}
          >
            <SelectTrigger id="observation-select" className="w-48">
              <SelectValue placeholder="Select observation" />
            </SelectTrigger>
            <SelectContent>
              {predictions.map((p) => (
                <SelectItem key={p.index} value={p.index.toString()}>
                  #{p.index} ({p.split})
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        {observation && (
          <>
            {/* Metadata badges */}
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="outline">
                Split: {observation.split}
              </Badge>
              {observation.true_label !== null && (
                <Badge variant="secondary">
                  True label: {observation.true_label}
                </Badge>
              )}
              <Badge variant="secondary">
                Predicted: {observation.posterior_mean >= 0.5 ? 1 : 0}
              </Badge>
              {observation.high_uncertainty && (
                <Badge variant="destructive">High uncertainty</Badge>
              )}
              {observation.boundary_straddle && (
                <Badge variant="destructive">Straddles boundary</Badge>
              )}
            </div>

            <Separator />

            {/* D3 interval chart */}
            <div className="w-full overflow-x-auto">
              <svg
                ref={svgRef}
                className="w-full max-w-[600px]"
                role="img"
                aria-label={`Posterior predictive distribution for observation ${observation.index}. Mean: ${observation.posterior_mean.toFixed(3)}, 95% CI: [${observation.ci_95_lower.toFixed(3)}, ${observation.ci_95_upper.toFixed(3)}]`}
              />
            </div>

            <Separator />

            {/* Numerical summary */}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <StatCell
                label="Posterior mean"
                value={observation.posterior_mean.toFixed(4)}
              />
              <StatCell
                label="Posterior median"
                value={observation.posterior_median.toFixed(4)}
              />
              <StatCell
                label="95% CI"
                value={`[${observation.ci_95_lower.toFixed(3)}, ${observation.ci_95_upper.toFixed(3)}]`}
              />
              <StatCell
                label="CI width"
                value={(
                  observation.ci_95_upper - observation.ci_95_lower
                ).toFixed(4)}
              />
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}

/** Small stat display cell. */
function StatCell({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-border p-3">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="text-sm font-semibold tabular-nums">{value}</p>
    </div>
  );
}
