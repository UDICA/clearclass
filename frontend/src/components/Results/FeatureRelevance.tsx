import { useRef, useEffect, useMemo } from "react";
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
import type { FeatureLengthScale } from "@/types";

interface FeatureRelevanceProps {
  /** Feature length-scale data sorted by rank (1 = most relevant). */
  features: FeatureLengthScale[];
}

const MARGIN = { top: 10, right: 40, bottom: 40, left: 160 };
const BAR_HEIGHT = 36;
const MIN_CHART_HEIGHT = 200;

/**
 * Horizontal bar chart showing feature relevance from ARD length-scale posteriors.
 *
 * Features are ranked from most relevant (rank 1, at top) to least relevant.
 * Shorter length-scale = more relevant (the GP function varies more quickly
 * along that feature dimension). Bars show median length-scale with 95% CI
 * error bars.
 */
export function FeatureRelevance({ features }: FeatureRelevanceProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  // Sort by rank ascending so rank 1 appears at top
  const sortedFeatures = useMemo(
    () => [...features].sort((a, b) => a.rank - b.rank),
    [features],
  );

  const chartHeight = useMemo(
    () =>
      Math.max(
        MIN_CHART_HEIGHT,
        MARGIN.top + MARGIN.bottom + sortedFeatures.length * BAR_HEIGHT,
      ),
    [sortedFeatures],
  );

  const CHART_WIDTH = 700;

  useEffect(() => {
    if (!svgRef.current || !containerRef.current || sortedFeatures.length === 0) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const tooltip = createChartTooltip(containerRef.current);
    const totalFeatures = sortedFeatures.length;

    const innerWidth = CHART_WIDTH - MARGIN.left - MARGIN.right;
    const innerHeight =
      chartHeight - MARGIN.top - MARGIN.bottom;

    const g = svg
      .attr("viewBox", `0 0 ${CHART_WIDTH} ${chartHeight}`)
      .attr("preserveAspectRatio", "xMidYMid meet")
      .append("g")
      .attr("transform", `translate(${MARGIN.left},${MARGIN.top})`);

    // X scale: length-scale values
    const xMax =
      d3.max(sortedFeatures, (d) => d.ci_95_upper) ?? 1;
    const x = d3
      .scaleLinear()
      .domain([0, xMax * 1.1])
      .range([0, innerWidth]);

    // Y scale: one band per feature
    const y = d3
      .scaleBand()
      .domain(sortedFeatures.map((d) => d.feature_name))
      .range([0, innerHeight])
      .padding(0.3);

    // Bars (median length-scale) with tooltip and hover
    g.selectAll(".bar")
      .data(sortedFeatures)
      .enter()
      .append("rect")
      .attr("class", "bar")
      .attr("x", 0)
      .attr("y", (d) => y(d.feature_name) ?? 0)
      .attr("width", (d) => x(d.median))
      .attr("height", y.bandwidth())
      .attr("fill", "var(--color-primary)")
      .attr("opacity", 0.6)
      .attr("rx", 3)
      .style("cursor", "default")
      .on("mousemove", (event: MouseEvent, d) => {
        d3.select(event.currentTarget as SVGRectElement).attr("opacity", 0.85);
        tooltip.show(
          event,
          `<b>${d.feature_name}</b><br/>` +
            `Median: ${d.median.toFixed(3)}<br/>` +
            `95% CI: [${d.ci_95_lower.toFixed(3)}, ${d.ci_95_upper.toFixed(3)}]<br/>` +
            `Rank: ${d.rank} of ${totalFeatures}`,
        );
      })
      .on("mouseleave", (event: MouseEvent) => {
        d3.select(event.currentTarget as SVGRectElement).attr("opacity", 0.6);
        tooltip.hide();
      });

    // Error bars (95% CI)
    sortedFeatures.forEach((d) => {
      const cy = (y(d.feature_name) ?? 0) + y.bandwidth() / 2;

      // Horizontal line
      g.append("line")
        .attr("x1", x(d.ci_95_lower))
        .attr("x2", x(d.ci_95_upper))
        .attr("y1", cy)
        .attr("y2", cy)
        .attr("stroke", "var(--color-primary)")
        .attr("stroke-width", 1.5);

      // Caps
      const capHeight = y.bandwidth() * 0.3;

      g.append("line")
        .attr("x1", x(d.ci_95_lower))
        .attr("x2", x(d.ci_95_lower))
        .attr("y1", cy - capHeight)
        .attr("y2", cy + capHeight)
        .attr("stroke", "var(--color-primary)")
        .attr("stroke-width", 1.5);

      g.append("line")
        .attr("x1", x(d.ci_95_upper))
        .attr("x2", x(d.ci_95_upper))
        .attr("y1", cy - capHeight)
        .attr("y2", cy + capHeight)
        .attr("stroke", "var(--color-primary)")
        .attr("stroke-width", 1.5);
    });

    // X axis
    const xAxisGroup = g
      .append("g")
      .attr("transform", `translate(0,${innerHeight})`)
      .call(d3.axisBottom(x).ticks(6));
    styleAxis(xAxisGroup);

    // X axis label
    g.append("text")
      .attr("x", innerWidth / 2)
      .attr("y", innerHeight + 32)
      .attr("text-anchor", "middle")
      .attr("fill", "currentColor")
      .attr("font-size", "12px")
      .text("Length-scale (shorter = more relevant)");

    // Y axis (feature names)
    g.append("g")
      .call(d3.axisLeft(y))
      .call((axis) => axis.select(".domain").remove())
      .call((axis) => axis.selectAll(".tick line").remove())
      .call((axis) =>
        axis
          .selectAll(".tick text")
          .attr("fill", "currentColor")
          .attr("font-size", "12px"),
      );

    return () => {
      tooltip.destroy();
    };
  }, [sortedFeatures, chartHeight]);

  if (features.length === 0) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Feature Relevance</CardTitle>
          <CardDescription>
            No feature relevance data available.
          </CardDescription>
        </CardHeader>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Feature Relevance</CardTitle>
        <CardDescription className="space-y-2">
          <span className="block">
            Each feature receives its own length-scale parameter during model
            training. A shorter bar means the model&apos;s predictions change more
            rapidly along that feature — it&apos;s more influential to the
            classification. A longer bar means the model is relatively
            insensitive to changes in that feature.
          </span>
          <span className="block">
            Example: if &quot;monthly_spend&quot; has a length-scale of 0.8 and
            &quot;tenure_months&quot; has 2.5, the model relies more heavily on
            monthly_spend — small changes in spending shift the predicted churn
            probability more than equivalent changes in tenure. Error bars show
            the 95% credible interval: a narrow interval means the model is
            confident about that feature&apos;s importance; a wide interval means
            the evidence is less conclusive.
          </span>
        </CardDescription>
      </CardHeader>
      <CardContent>
        <div ref={containerRef} className="w-full overflow-x-auto">
          <svg
            ref={svgRef}
            className="w-full"
            role="img"
            aria-label={`Feature relevance chart showing ${features.length} features ranked by ARD length-scale`}
          />
        </div>
        <p className="text-xs text-muted-foreground mt-3">
          Shorter bar = stronger influence on predictions. Hover any bar for details.
        </p>
      </CardContent>
    </Card>
  );
}
