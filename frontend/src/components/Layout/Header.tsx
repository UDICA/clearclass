import type { AppView } from "@/types";

interface HeaderProps {
  currentView: AppView;
}

/**
 * Top header bar showing the application name and a brief description
 * of the current view. Keyboard-accessible — no interactive elements here
 * beyond what the browser provides natively.
 */
export function Header({ currentView }: HeaderProps) {
  const subtitle: Record<AppView, string> = {
    upload: "Upload & Configure",
    fitting: "Model Fitting",
    results: "Results",
  };

  return (
    <header className="border-b border-border bg-card px-6 py-4">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-foreground">
            ClearClass
          </h1>
          <p className="text-sm text-muted-foreground">
            Binary classification with uncertainty you can actually use
          </p>
        </div>
        <div className="text-sm font-medium text-muted-foreground">
          {subtitle[currentView]}
        </div>
      </div>
    </header>
  );
}
