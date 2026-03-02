/**
 * Reusable D3 chart tooltip utility.
 *
 * Creates an absolutely-positioned <div> inside a chart container element,
 * styled to match the shadcn popover theme. Positioning uses client
 * coordinates relative to the container's bounding rect, avoiding SVG
 * viewBox coordinate issues entirely.
 *
 * Usage:
 *   const tip = createChartTooltip(containerDiv);
 *   svg.on("mousemove", (event) => tip.show(event, "<b>Value:</b> 42"));
 *   svg.on("mouseleave", () => tip.hide());
 *   // In useEffect cleanup:
 *   return () => tip.destroy();
 */

export interface ChartTooltip {
  /** Position the tooltip near the cursor and display the given HTML. */
  show: (event: MouseEvent, html: string) => void;
  /** Hide the tooltip without removing it from the DOM. */
  hide: () => void;
  /** Remove the tooltip element from the DOM entirely (cleanup). */
  destroy: () => void;
}

/** Pixel offset between the cursor and the tooltip edge. */
const CURSOR_OFFSET = 12;

/**
 * Create a tooltip element attached to the given container.
 *
 * The container must have `position: relative` (or `absolute`/`fixed`) for
 * the absolutely-positioned tooltip to align correctly. If the container's
 * computed position is `static`, this function sets it to `relative`
 * automatically so callers don't need to remember.
 */
export function createChartTooltip(container: HTMLElement): ChartTooltip {
  // Ensure the container is a positioning context.
  const computed = getComputedStyle(container);
  if (computed.position === "static") {
    container.style.position = "relative";
  }

  const el = document.createElement("div");

  // Tailwind utility classes matching the shadcn popover/tooltip theme tokens.
  el.className = [
    "absolute",
    "z-50",
    "pointer-events-none",
    "bg-popover",
    "text-popover-foreground",
    "border",
    "border-border",
    "rounded-md",
    "shadow-md",
    "px-3",
    "py-1.5",
    "text-xs",
    "transition-opacity",
    "duration-100",
    "opacity-0",
  ].join(" ");

  el.style.display = "none";
  container.appendChild(el);

  function show(event: MouseEvent, html: string): void {
    el.innerHTML = html;
    el.style.display = "block";

    // Force a layout so we can measure the tooltip dimensions.
    const tipRect = el.getBoundingClientRect();
    const containerRect = container.getBoundingClientRect();

    // Cursor position relative to the container's top-left corner.
    let left = event.clientX - containerRect.left + CURSOR_OFFSET;
    let top = event.clientY - containerRect.top + CURSOR_OFFSET;

    // Flip horizontally if the tooltip would overflow the right edge.
    if (left + tipRect.width > containerRect.width) {
      left = event.clientX - containerRect.left - tipRect.width - CURSOR_OFFSET;
    }

    // Flip vertically if the tooltip would overflow the bottom edge.
    if (top + tipRect.height > containerRect.height) {
      top = event.clientY - containerRect.top - tipRect.height - CURSOR_OFFSET;
    }

    // Clamp to container boundaries so the tooltip is never partially hidden.
    left = Math.max(0, Math.min(left, containerRect.width - tipRect.width));
    top = Math.max(0, Math.min(top, containerRect.height - tipRect.height));

    el.style.left = `${left}px`;
    el.style.top = `${top}px`;
    el.style.opacity = "1";
  }

  function hide(): void {
    el.style.opacity = "0";
    el.style.display = "none";
  }

  function destroy(): void {
    if (el.parentNode) {
      el.parentNode.removeChild(el);
    }
  }

  return { show, hide, destroy };
}
