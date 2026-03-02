import { useState, useRef, useEffect, useMemo, useCallback } from "react";
import * as d3 from "d3";
import { styleAxis } from "@/utils/d3-helpers";
import { createChartTooltip } from "@/utils/d3-tooltip";
import type { ChartTooltip } from "@/utils/d3-tooltip";
import { usePosteriorSamples } from "@/hooks/usePosteriorSamples";
import { MetricCard } from "@/components/Results/MetricCard";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import type { ObservationPrediction } from "@/types";

interface ObservationViewProps {
  /** All predictions (train + test combined). */
  predictions: ObservationPrediction[];
  /** Currently selected observation index, controlled by parent. */
  selectedIndex: number | null;
  /** Callback to change the selected observation. */
  onSelectObservation: (index: number) => void;
  /** The fitting job ID (needed for posterior samples fetch). */
  jobId: string;
}

/** Margin configuration for the interval chart. */
const MARGIN = { top: 20, right: 30, bottom: 40, left: 50 };
const CHART_WIDTH = 600;
const CHART_HEIGHT = 280;

/** Margin configuration for the density chart. */
const DENSITY_MARGIN = { top: 10, right: 30, bottom: 35, left: 50 };
const DENSITY_WIDTH = 600;
const DENSITY_HEIGHT = 220;

/**
 * Displays the posterior predictive distribution for a single observation.
 *
 * Users select an observation via a dropdown, and the component renders
 * a horizontal interval chart over [0,1] showing the 50%, 80%, and 95%
 * credible intervals, posterior mean, median, and the 0.5 decision boundary.
 * Below that, a KDE density + histogram chart shows the full posterior
 * sample distribution when samples are available.
 */
/** Maximum items shown in the search dropdown. */
const MAX_RESULTS = 20;

/**
 * Epanechnikov kernel: k(u) = (3/4)(1 - u^2) for |u| <= 1, else 0.
 * Efficient and optimal in terms of mean integrated squared error.
 */
function epanechnikovKernel(u: number): number {
  return Math.abs(u) <= 1 ? 0.75 * (1 - u * u) : 0;
}

/**
 * Compute Kernel Density Estimate at a set of evaluation points.
 * Uses Epanechnikov kernel with the given bandwidth.
 */
function computeKDE(
  samples: number[],
  evalPoints: number[],
  bandwidth: number,
): number[] {
  const n = samples.length;
  return evalPoints.map((x) => {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sum += epanechnikovKernel((x - samples[i]) / bandwidth);
    }
    return sum / (n * bandwidth);
  });
}

/**
 * Silverman's rule of thumb for bandwidth selection:
 * h = 0.9 * min(std, IQR/1.34) * n^(-0.2)
 */
function silvermanBandwidth(samples: number[]): number {
  const n = samples.length;
  if (n < 2) return 0.05;

  const sorted = [...samples].sort((a, b) => a - b);
  const mean = d3.mean(sorted) ?? 0;
  const std = Math.sqrt(
    d3.sum(sorted, (s) => (s - mean) * (s - mean)) / (n - 1),
  );

  const q1 = d3.quantile(sorted, 0.25) ?? 0;
  const q3 = d3.quantile(sorted, 0.75) ?? 1;
  const iqr = q3 - q1;

  const spread = Math.min(std, iqr / 1.34);
  // Guard against zero spread (all identical samples)
  if (spread === 0) return 0.05;

  return 0.9 * spread * Math.pow(n, -0.2);
}

export function ObservationView({
  predictions,
  selectedIndex,
  onSelectObservation,
  jobId,
}: ObservationViewProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const intervalContainerRef = useRef<HTMLDivElement>(null);
  const densitySvgRef = useRef<SVGSVGElement>(null);
  const densityContainerRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLUListElement>(null);

  const [searchText, setSearchText] = useState("");
  const [isOpen, setIsOpen] = useState(false);
  const [highlightedIdx, setHighlightedIdx] = useState(-1);

  const { samples, isLoading: samplesLoading } = usePosteriorSamples(
    jobId,
    selectedIndex,
  );

  const observation = useMemo(
    () => predictions.find((p) => p.index === selectedIndex) ?? null,
    [predictions, selectedIndex],
  );

  // Filter predictions by search text (match observation index)
  const filteredPredictions = useMemo(() => {
    if (!searchText.trim()) return predictions.slice(0, MAX_RESULTS);
    return predictions
      .filter((p) => p.index.toString().includes(searchText.trim()))
      .slice(0, MAX_RESULTS);
  }, [predictions, searchText]);

  const selectObservation = useCallback(
    (index: number) => {
      onSelectObservation(index);
      setSearchText("");
      setIsOpen(false);
      setHighlightedIdx(-1);
    },
    [onSelectObservation],
  );

  // Scroll highlighted item into view
  useEffect(() => {
    if (highlightedIdx < 0 || !listRef.current) return;
    const item = listRef.current.children[highlightedIdx] as HTMLElement | undefined;
    item?.scrollIntoView({ block: "nearest" });
  }, [highlightedIdx]);

  function handleKeyDown(e: React.KeyboardEvent) {
    if (!isOpen && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
      setIsOpen(true);
      setHighlightedIdx(0);
      e.preventDefault();
      return;
    }

    if (!isOpen) return;

    switch (e.key) {
      case "ArrowDown":
        e.preventDefault();
        setHighlightedIdx((prev) =>
          prev < filteredPredictions.length - 1 ? prev + 1 : prev,
        );
        break;
      case "ArrowUp":
        e.preventDefault();
        setHighlightedIdx((prev) => (prev > 0 ? prev - 1 : 0));
        break;
      case "Enter":
        e.preventDefault();
        if (highlightedIdx >= 0 && highlightedIdx < filteredPredictions.length) {
          selectObservation(filteredPredictions[highlightedIdx].index);
        }
        break;
      case "Escape":
        e.preventDefault();
        setIsOpen(false);
        setHighlightedIdx(-1);
        break;
    }
  }

  // Render D3 interval chart whenever the selected observation changes
  useEffect(() => {
    if (!svgRef.current || !intervalContainerRef.current || !observation) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const tooltip = createChartTooltip(intervalContainerRef.current);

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

    // CI rects with tooltip hover
    const ciIntervals = [
      {
        label: "95% CI",
        lower: observation.ci_95_lower,
        upper: observation.ci_95_upper,
        yOff: 30,
        height: 60,
        baseOpacity: 0.15,
        hoverOpacity: 0.3,
        rx: 4,
      },
      {
        label: "80% CI",
        lower: observation.ci_80_lower,
        upper: observation.ci_80_upper,
        yOff: 22,
        height: 44,
        baseOpacity: 0.25,
        hoverOpacity: 0.4,
        rx: 3,
      },
      {
        label: "50% CI",
        lower: observation.ci_50_lower,
        upper: observation.ci_50_upper,
        yOff: 14,
        height: 28,
        baseOpacity: 0.4,
        hoverOpacity: 0.6,
        rx: 2,
      },
    ];

    ciIntervals.forEach((ci) => {
      g.append("rect")
        .attr("x", x(ci.lower))
        .attr("y", centerY - ci.yOff)
        .attr("width", x(ci.upper) - x(ci.lower))
        .attr("height", ci.height)
        .attr("fill", "var(--color-primary)")
        .attr("opacity", ci.baseOpacity)
        .attr("rx", ci.rx)
        .style("cursor", "default")
        .on("mousemove", (event: MouseEvent) => {
          d3.select(event.currentTarget as SVGRectElement).attr("opacity", ci.hoverOpacity);
          tooltip.show(
            event,
            `<b>${ci.label}:</b> [${ci.lower.toFixed(3)}, ${ci.upper.toFixed(3)}]`,
          );
        })
        .on("mouseleave", (event: MouseEvent) => {
          d3.select(event.currentTarget as SVGRectElement).attr("opacity", ci.baseOpacity);
          tooltip.hide();
        });
    });

    // Posterior median — vertical line with tooltip
    g.append("line")
      .attr("x1", x(observation.posterior_median))
      .attr("x2", x(observation.posterior_median))
      .attr("y1", centerY - 34)
      .attr("y2", centerY + 34)
      .attr("stroke", "var(--color-primary)")
      .attr("stroke-width", 1.5)
      .attr("stroke-dasharray", "3,3")
      .style("pointer-events", "stroke")
      .style("cursor", "default")
      .on("mousemove", (event: MouseEvent) => {
        d3.select(event.currentTarget as SVGLineElement).attr("stroke-width", 3);
        tooltip.show(
          event,
          `<b>Posterior median:</b> ${observation.posterior_median.toFixed(4)}`,
        );
      })
      .on("mouseleave", (event: MouseEvent) => {
        d3.select(event.currentTarget as SVGLineElement).attr("stroke-width", 1.5);
        tooltip.hide();
      });

    // Posterior mean — solid dot with tooltip
    g.append("circle")
      .attr("cx", x(observation.posterior_mean))
      .attr("cy", centerY)
      .attr("r", 6)
      .attr("fill", "var(--color-primary)")
      .attr("stroke", "white")
      .attr("stroke-width", 2)
      .style("cursor", "default")
      .on("mousemove", (event: MouseEvent) => {
        d3.select(event.currentTarget as SVGCircleElement).attr("r", 8);
        tooltip.show(
          event,
          `<b>Posterior mean:</b> ${observation.posterior_mean.toFixed(4)}`,
        );
      })
      .on("mouseleave", (event: MouseEvent) => {
        d3.select(event.currentTarget as SVGCircleElement).attr("r", 6);
        tooltip.hide();
      });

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

    // Mean dot legend — positioned after the CI legend items
    const meanLegendX = legendItems.length * 100 + 10;
    g.append("circle")
      .attr("cx", meanLegendX)
      .attr("cy", legendY)
      .attr("r", 4)
      .attr("fill", "var(--color-primary)");

    g.append("text")
      .attr("x", meanLegendX + 8)
      .attr("y", legendY + 3)
      .attr("fill", "currentColor")
      .attr("font-size", "11px")
      .text("Mean");

    // Median line legend
    const medianLegendX = meanLegendX + 55;
    g.append("line")
      .attr("x1", medianLegendX)
      .attr("x2", medianLegendX + 14)
      .attr("y1", legendY)
      .attr("y2", legendY)
      .attr("stroke", "var(--color-primary)")
      .attr("stroke-width", 1.5)
      .attr("stroke-dasharray", "3,3");

    g.append("text")
      .attr("x", medianLegendX + 18)
      .attr("y", legendY + 3)
      .attr("fill", "currentColor")
      .attr("font-size", "11px")
      .text("Median");

    // X axis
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
      .attr("x", innerWidth / 2)
      .attr("y", innerHeight + 14)
      .attr("text-anchor", "middle")
      .attr("fill", "currentColor")
      .attr("font-size", "12px")
      .text("P(y = 1 | x)");

    return () => {
      tooltip.destroy();
    };
  }, [observation]);

  // Render the density chart (histogram + KDE) when samples arrive
  useEffect(() => {
    if (!densitySvgRef.current || !densityContainerRef.current || !samples || !observation) return;

    const svg = d3.select(densitySvgRef.current);
    svg.selectAll("*").remove();

    const innerWidth = DENSITY_WIDTH - DENSITY_MARGIN.left - DENSITY_MARGIN.right;
    const innerHeight = DENSITY_HEIGHT - DENSITY_MARGIN.top - DENSITY_MARGIN.bottom;

    const g = svg
      .attr("viewBox", `0 0 ${DENSITY_WIDTH} ${DENSITY_HEIGHT}`)
      .attr("preserveAspectRatio", "xMidYMid meet")
      .append("g")
      .attr("transform", `translate(${DENSITY_MARGIN.left},${DENSITY_MARGIN.top})`);

    // X scale: probability [0, 1]
    const x = d3.scaleLinear().domain([0, 1]).range([0, innerWidth]);

    // Create histogram bins
    const binGenerator = d3.bin().domain([0, 1]).thresholds(40);
    const bins = binGenerator(samples);

    // Normalize bins to density (area = 1)
    const binWidth = bins.length > 0 ? ((bins[0].x1 ?? 0) - (bins[0].x0 ?? 0)) : 0.025;
    const totalSamples = samples.length;

    // Compute KDE
    const bandwidth = silvermanBandwidth(samples);
    const nEvalPoints = 200;
    const evalPoints = d3.range(0, 1 + 1 / nEvalPoints, 1 / nEvalPoints);
    const kdeValues = computeKDE(samples, evalPoints, bandwidth);

    // Y scale: based on max of KDE or normalized bin heights
    const maxBinDensity = d3.max(bins, (b) => b.length / (totalSamples * binWidth)) ?? 0;
    const maxKdeDensity = d3.max(kdeValues) ?? 0;
    const maxDensity = Math.max(maxBinDensity, maxKdeDensity) * 1.1; // 10% headroom

    const y = d3.scaleLinear().domain([0, maxDensity]).range([innerHeight, 0]);

    // Shaded 95% CI region
    g.append("rect")
      .attr("x", x(observation.ci_95_lower))
      .attr("y", 0)
      .attr("width", x(observation.ci_95_upper) - x(observation.ci_95_lower))
      .attr("height", innerHeight)
      .attr("fill", "var(--color-primary)")
      .attr("opacity", 0.08);

    // Histogram bars
    const tooltip: ChartTooltip = createChartTooltip(densityContainerRef.current);

    g.selectAll(".hist-bar")
      .data(bins)
      .enter()
      .append("rect")
      .attr("class", "hist-bar")
      .attr("x", (d) => x(d.x0 ?? 0) + 1)
      .attr("y", (d) => y(d.length / (totalSamples * binWidth)))
      .attr("width", (d) => Math.max(0, x(d.x1 ?? 0) - x(d.x0 ?? 0) - 1))
      .attr("height", (d) => innerHeight - y(d.length / (totalSamples * binWidth)))
      .attr("fill", "var(--color-primary)")
      .attr("opacity", 0.2)
      .on("mousemove", (event: MouseEvent, d) => {
        const lo = (d.x0 ?? 0).toFixed(3);
        const hi = (d.x1 ?? 0).toFixed(3);
        tooltip.show(
          event,
          `<b>Bin:</b> [${lo}, ${hi})<br/><b>Count:</b> ${d.length}`,
        );
      })
      .on("mouseleave", () => {
        tooltip.hide();
      });

    // KDE filled area
    const kdeData: [number, number][] = evalPoints.map((xVal, i) => [xVal, kdeValues[i]]);

    const area = d3
      .area<[number, number]>()
      .x((d) => x(d[0]))
      .y0(innerHeight)
      .y1((d) => y(d[1]))
      .curve(d3.curveBasis);

    g.append("path")
      .datum(kdeData)
      .attr("d", area)
      .attr("fill", "var(--color-primary)")
      .attr("opacity", 0.12);

    // KDE line
    const line = d3
      .line<[number, number]>()
      .x((d) => x(d[0]))
      .y((d) => y(d[1]))
      .curve(d3.curveBasis);

    g.append("path")
      .datum(kdeData)
      .attr("d", line)
      .attr("fill", "none")
      .attr("stroke", "var(--color-primary)")
      .attr("stroke-width", 2);

    // Decision boundary at 0.5 (dashed)
    g.append("line")
      .attr("x1", x(0.5))
      .attr("x2", x(0.5))
      .attr("y1", 0)
      .attr("y2", innerHeight)
      .attr("stroke", "currentColor")
      .attr("stroke-dasharray", "4,4")
      .attr("stroke-opacity", 0.4);

    // Posterior mean (solid line)
    g.append("line")
      .attr("x1", x(observation.posterior_mean))
      .attr("x2", x(observation.posterior_mean))
      .attr("y1", 0)
      .attr("y2", innerHeight)
      .attr("stroke", "var(--color-primary)")
      .attr("stroke-width", 2);

    // X axis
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

    // Y axis
    const yAxisGroup = g
      .append("g")
      .call(d3.axisLeft(y).ticks(5));
    styleAxis(yAxisGroup);

    // X axis label
    g.append("text")
      .attr("x", innerWidth / 2)
      .attr("y", innerHeight + 28)
      .attr("text-anchor", "middle")
      .attr("fill", "currentColor")
      .attr("font-size", "12px")
      .text("P(y = 1 | x)");

    // Y axis label
    g.append("text")
      .attr("transform", "rotate(-90)")
      .attr("x", -innerHeight / 2)
      .attr("y", -38)
      .attr("text-anchor", "middle")
      .attr("fill", "currentColor")
      .attr("font-size", "12px")
      .text("Density");

    return () => {
      tooltip.destroy();
    };
  }, [samples, observation]);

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
        {/* Searchable observation selector */}
        <div className="relative max-w-sm">
          <label
            htmlFor="observation-search"
            className="mb-1 block text-sm font-medium"
          >
            Observation (CSV row #)
          </label>
          <input
            ref={inputRef}
            id="observation-search"
            type="text"
            className="h-9 w-full rounded-md border border-input bg-transparent px-3 py-1 text-sm shadow-sm transition-colors placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            placeholder="Search by CSV row number..."
            value={searchText}
            onChange={(e) => {
              setSearchText(e.target.value);
              setIsOpen(true);
              setHighlightedIdx(0);
            }}
            onFocus={() => setIsOpen(true)}
            onBlur={() => {
              // Delay close so click on list item fires first
              setTimeout(() => setIsOpen(false), 150);
            }}
            onKeyDown={handleKeyDown}
            role="combobox"
            aria-expanded={isOpen}
            aria-controls="observation-listbox"
            aria-activedescendant={
              highlightedIdx >= 0
                ? `obs-option-${filteredPredictions[highlightedIdx]?.index}`
                : undefined
            }
            autoComplete="off"
          />
          {selectedIndex !== null && !searchText && (
            <span className="pointer-events-none absolute right-3 top-[calc(50%+10px)] -translate-y-1/2 text-xs text-muted-foreground">
              #{selectedIndex}
            </span>
          )}
          {isOpen && filteredPredictions.length > 0 && (
            <ul
              ref={listRef}
              id="observation-listbox"
              role="listbox"
              className="absolute z-50 mt-1 max-h-60 w-full overflow-auto rounded-md border border-border bg-popover shadow-md"
            >
              {filteredPredictions.map((p, i) => (
                <li
                  key={p.index}
                  id={`obs-option-${p.index}`}
                  role="option"
                  aria-selected={p.index === selectedIndex}
                  className={`cursor-pointer px-3 py-1.5 text-sm ${
                    i === highlightedIdx
                      ? "bg-accent text-accent-foreground"
                      : "hover:bg-muted/50"
                  } ${p.index === selectedIndex ? "font-medium" : ""}`}
                  onMouseDown={(e) => {
                    e.preventDefault();
                    selectObservation(p.index);
                  }}
                  onMouseEnter={() => setHighlightedIdx(i)}
                >
                  <span className="tabular-nums">
                    #{p.index}
                  </span>{" "}
                  <span className="text-muted-foreground">
                    ({p.split}) — mean: {p.posterior_mean.toFixed(3)}
                  </span>
                </li>
              ))}
            </ul>
          )}
          {isOpen && searchText && filteredPredictions.length === 0 && (
            <div className="absolute z-50 mt-1 w-full rounded-md border border-border bg-popover px-3 py-2 text-sm text-muted-foreground shadow-md">
              No observations matching &quot;{searchText}&quot;
            </div>
          )}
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
            <div ref={intervalContainerRef} className="w-full overflow-x-auto">
              <svg
                ref={svgRef}
                className="w-full max-w-[600px]"
                role="img"
                aria-label={`Posterior predictive distribution for observation ${observation.index}. Mean: ${observation.posterior_mean.toFixed(3)}, 95% CI: [${observation.ci_95_lower.toFixed(3)}, ${observation.ci_95_upper.toFixed(3)}]`}
              />
            </div>

            <Separator />

            {/* Posterior density chart (histogram + KDE) */}
            <div>
              <h4 className="mb-2 text-sm font-medium">
                Posterior Density
              </h4>
              {samplesLoading && (
                <div
                  className="h-[220px] w-full max-w-[600px] animate-pulse rounded-md bg-muted"
                  aria-label="Loading posterior samples"
                />
              )}
              {!samplesLoading && samples && (
                <div
                  ref={densityContainerRef}
                  className="w-full overflow-x-auto"
                >
                  <svg
                    ref={densitySvgRef}
                    className="w-full max-w-[600px]"
                    role="img"
                    aria-label={`Posterior density for observation ${observation.index}. ${samples.length} samples, mean: ${observation.posterior_mean.toFixed(3)}`}
                  />
                </div>
              )}
              {!samplesLoading && !samples && (
                <p className="text-sm text-muted-foreground">
                  Posterior samples not available for this observation.
                </p>
              )}
            </div>

            <Separator />

            {/* Numerical summary */}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <MetricCard
                label="Posterior mean"
                value={observation.posterior_mean.toFixed(4)}
              />
              <MetricCard
                label="Posterior median"
                value={observation.posterior_median.toFixed(4)}
              />
              <MetricCard
                label="95% CI"
                value={`[${observation.ci_95_lower.toFixed(3)}, ${observation.ci_95_upper.toFixed(3)}]`}
              />
              <MetricCard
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
