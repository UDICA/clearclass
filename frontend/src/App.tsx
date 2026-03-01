import { useState, useCallback, useEffect, useMemo } from "react";
import { Header } from "@/components/Layout/Header";
import { Sidebar } from "@/components/Layout/Sidebar";
import { Footer } from "@/components/Layout/Footer";
import { UploadView } from "@/components/Upload/UploadView";
import type { AppView, FitRequest, UploadResponse } from "@/types";
import { startFitting } from "@/services/api";

/**
 * Root application component. Manages the three-step workflow:
 *   1. Upload & Configure — load data, pick model settings
 *   2. Fitting — MCMC sampling progress
 *   3. Results — predictions, diagnostics, feature relevance
 *
 * Navigation is state-based (no router). Views unlock progressively:
 * fitting requires a successful upload, results require a completed fit.
 */
function App() {
  const [currentView, setCurrentView] = useState<AppView>("upload");
  const [uploadData, setUploadData] = useState<UploadResponse | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [fitCompleted, setFitCompleted] = useState(false);
  const [fitStarting, setFitStarting] = useState(false);
  const [fitStartError, setFitStartError] = useState<string | null>(null);

  // Views unlock progressively based on what data is available.
  // Memoized to avoid re-creating the object (and re-registering keyboard
  // listeners / re-wrapping handleNavigate) on every render.
  const enabledViews = useMemo<Record<AppView, boolean>>(
    () => ({
      upload: true,
      fitting: uploadData !== null,
      results: fitCompleted,
    }),
    [uploadData, fitCompleted],
  );

  const handleNavigate = useCallback(
    (view: AppView) => {
      if (enabledViews[view]) {
        setCurrentView(view);
      }
    },
    [enabledViews],
  );

  /** Called when upload or demo load succeeds. */
  const handleUploadComplete = useCallback((data: UploadResponse) => {
    setUploadData(data);
    // Reset fit state when new data is uploaded
    setJobId(null);
    setFitCompleted(false);
    setFitStartError(null);
  }, []);

  /** Called when "Start Fitting" is clicked. Calls API and transitions to fitting view. */
  const handleStartFitting = useCallback(async (config: FitRequest) => {
    setFitStarting(true);
    setFitStartError(null);
    try {
      const response = await startFitting(config);
      setJobId(response.job_id);
      setFitCompleted(false);
      setCurrentView("fitting");
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to start fitting.";
      setFitStartError(message);
    } finally {
      setFitStarting(false);
    }
  }, []);

  /** Called when fitting job completes. Unlocks results view. */
  const handleFitComplete = useCallback(() => {
    setFitCompleted(true);
    setCurrentView("results");
  }, []);

  // Global keyboard shortcuts: Alt+1/2/3 to switch views
  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      if (!e.altKey) return;

      const viewMap: Record<string, AppView> = {
        "1": "upload",
        "2": "fitting",
        "3": "results",
      };

      const view = viewMap[e.key];
      if (view && enabledViews[view]) {
        e.preventDefault();
        setCurrentView(view);
      }
    }

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [enabledViews]);

  return (
    <div className="flex h-screen flex-col bg-background text-foreground">
      <Header currentView={currentView} />
      <div className="flex flex-1 overflow-hidden">
        <Sidebar
          currentView={currentView}
          onNavigate={handleNavigate}
          enabledViews={enabledViews}
        />
        <main className="flex-1 overflow-auto p-6" role="main">
          {currentView === "upload" && (
            <UploadView
              uploadData={uploadData}
              onUploadComplete={handleUploadComplete}
              onStartFitting={handleStartFitting}
              isFitStarting={fitStarting}
              fitStartError={fitStartError}
            />
          )}
          {currentView === "fitting" && (
            <FittingPlaceholder
              jobId={jobId}
              onFitComplete={handleFitComplete}
            />
          )}
          {currentView === "results" && (
            <ResultsPlaceholder jobId={jobId} />
          )}
        </main>
      </div>
      <Footer />
    </div>
  );
}

// --- Placeholder components (replaced in later phases) ---

function FittingPlaceholder({
  jobId,
  onFitComplete: _onFitComplete,
}: {
  jobId: string | null;
  onFitComplete: () => void;
}) {
  return (
    <div className="space-y-4">
      <h2 className="text-lg font-semibold">Model Fitting</h2>
      <p className="text-sm text-muted-foreground">
        {jobId
          ? `Fitting job ${jobId} in progress...`
          : "No fitting job started yet."}
      </p>
    </div>
  );
}

function ResultsPlaceholder({ jobId }: { jobId: string | null }) {
  return (
    <div className="space-y-4">
      <h2 className="text-lg font-semibold">Results</h2>
      <p className="text-sm text-muted-foreground">
        {jobId
          ? `Viewing results for job ${jobId}`
          : "No results available."}
      </p>
    </div>
  );
}

export default App;
