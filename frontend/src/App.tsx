import { useState, useCallback, useEffect } from "react";
import { Header } from "@/components/Layout/Header";
import { Sidebar } from "@/components/Layout/Sidebar";
import { Footer } from "@/components/Layout/Footer";
import type { AppView, UploadResponse } from "@/types";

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

  // Views unlock progressively based on what data is available
  const enabledViews: Record<AppView, boolean> = {
    upload: true,
    fitting: uploadData !== null,
    results: fitCompleted,
  };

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
  }, []);

  /** Called when "Start Fitting" is clicked. Transitions to fitting view. */
  const handleFitStart = useCallback((newJobId: string) => {
    setJobId(newJobId);
    setFitCompleted(false);
    setCurrentView("fitting");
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
            <UploadPlaceholder
              uploadData={uploadData}
              onUploadComplete={handleUploadComplete}
              onFitStart={handleFitStart}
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

// --- Placeholder components (replaced in Tasks 8.x and later phases) ---

function UploadPlaceholder({
  uploadData,
  onUploadComplete: _onUploadComplete,
  onFitStart: _onFitStart,
}: {
  uploadData: UploadResponse | null;
  onUploadComplete: (data: UploadResponse) => void;
  onFitStart: (jobId: string) => void;
}) {
  return (
    <div className="space-y-4">
      <h2 className="text-lg font-semibold">Upload &amp; Configure</h2>
      <p className="text-sm text-muted-foreground">
        {uploadData
          ? `Dataset loaded: ${uploadData.stats.n_rows} rows, ${uploadData.stats.n_features} features`
          : "Upload a CSV file or load the demo dataset to get started."}
      </p>
    </div>
  );
}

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
