/**
 * Minimal footer with keyboard shortcut reference.
 */
export function Footer() {
  return (
    <footer className="border-t border-border bg-card px-6 py-2">
      <div className="flex items-center justify-between text-xs text-muted-foreground">
        <span>
          Keyboard: <kbd className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px]">Alt+1/2/3</kbd> navigate steps
        </span>
        <span>
          Bayesian GP classifier — full predictive distributions, not point estimates
        </span>
      </div>
    </footer>
  );
}
