/**
 * Shared D3 utilities for consistent chart styling across all visualization
 * components. Centralizes axis styling so future theme changes are one-edit.
 */

import type { Selection } from "d3";

/**
 * Apply the standard ClearClass axis styling to a D3 axis group.
 *
 * Sets domain and tick lines to subtle currentColor, tick text to 11px.
 * Call this on the result of `g.append("g").call(d3.axisBottom(x))`.
 */
export function styleAxis(
  axisGroup: Selection<SVGGElement, unknown, null, undefined>,
): void {
  axisGroup
    .select(".domain")
    .attr("stroke", "currentColor")
    .attr("stroke-opacity", 0.3);
  axisGroup
    .selectAll(".tick line")
    .attr("stroke", "currentColor")
    .attr("stroke-opacity", 0.3);
  axisGroup
    .selectAll(".tick text")
    .attr("fill", "currentColor")
    .attr("font-size", "11px");
}
