import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import type { AppView } from "@/types";

interface SidebarProps {
  currentView: AppView;
  onNavigate: (view: AppView) => void;
  /** Whether each view is reachable (e.g., results only after fitting). */
  enabledViews: Record<AppView, boolean>;
}

interface NavItem {
  view: AppView;
  label: string;
  description: string;
  /** Keyboard shortcut hint displayed next to the label. */
  shortcut: string;
}

const NAV_ITEMS: NavItem[] = [
  {
    view: "upload",
    label: "1. Upload",
    description: "Load data and configure the model",
    shortcut: "Alt+1",
  },
  {
    view: "fitting",
    label: "2. Fitting",
    description: "MCMC sampling progress",
    shortcut: "Alt+2",
  },
  {
    view: "results",
    label: "3. Results",
    description: "Predictions and diagnostics",
    shortcut: "Alt+3",
  },
];

/**
 * Left sidebar with step-based navigation. Each step is a button that
 * can be focused and activated via keyboard (Tab + Enter/Space).
 * Disabled steps are visually muted and not focusable.
 */
export function Sidebar({
  currentView,
  onNavigate,
  enabledViews,
}: SidebarProps) {
  return (
    <nav
      className="w-56 shrink-0 border-r border-border bg-card"
      aria-label="Main navigation"
    >
      <div className="p-4">
        <p className="mb-3 text-xs font-medium uppercase tracking-wider text-muted-foreground">
          Workflow
        </p>
        <Separator className="mb-3" />
        <ul className="space-y-1" role="list">
          {NAV_ITEMS.map((item) => {
            const isActive = currentView === item.view;
            const isEnabled = enabledViews[item.view];

            return (
              <li key={item.view}>
                <Button
                  variant={isActive ? "secondary" : "ghost"}
                  className="w-full justify-start text-left h-auto py-2 px-3"
                  disabled={!isEnabled}
                  onClick={() => onNavigate(item.view)}
                  aria-current={isActive ? "step" : undefined}
                  aria-disabled={!isEnabled}
                  tabIndex={isEnabled ? 0 : -1}
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-medium">
                        {item.label}
                      </span>
                      <span className="text-[10px] text-muted-foreground">
                        {item.shortcut}
                      </span>
                    </div>
                    <p className="text-xs text-muted-foreground font-normal mt-0.5">
                      {item.description}
                    </p>
                  </div>
                </Button>
              </li>
            );
          })}
        </ul>
      </div>
    </nav>
  );
}
