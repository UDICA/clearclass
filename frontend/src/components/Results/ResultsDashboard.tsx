import { useCallback, useMemo, useState } from "react";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Tabs,
  TabsContent,
  TabsList,
  TabsTrigger,
} from "@/components/ui/tabs";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { useResults } from "@/hooks/useResults";
import { ObservationView } from "@/components/Results/ObservationView";
import { PopulationView } from "@/components/Results/PopulationView";
import { UncertaintyExplorer } from "@/components/Results/UncertaintyExplorer";
import { ThresholdAnalysis } from "@/components/Results/ThresholdAnalysis";
import { FeatureRelevance } from "@/components/Results/FeatureRelevance";
import { ComparisonView } from "@/components/Results/ComparisonView";
import { ExportPanel } from "@/components/Results/ExportPanel";
import type { ObservationPrediction } from "@/types";

interface ResultsDashboardProps {
  /** The ID of the completed fitting job. */
  jobId: string;
  /** The fitting method used (e.g., "full_gp", "hsgp", "comparison"). */
  methodUsed: string;
}

/**
 * Main results dashboard displayed after model fitting completes.
 *
 * Fetches all results data (predictions, diagnostics, feature relevance,
 * and optionally comparison) via the useResults hook, then renders a tabbed
 * interface with six (or seven) views plus an export panel.
 */
export function ResultsDashboard({
  jobId,
  methodUsed,
}: ResultsDashboardProps) {
  const isComparison = methodUsed === "comparison";

  const { predictions, featureRelevance, comparison, isLoading, error } =
    useResults(jobId, isComparison);

  // Combine train + test predictions into a single flat array
  const allPredictions = useMemo<ObservationPrediction[]>(() => {
    if (!predictions) return [];
    return [
      ...predictions.train_predictions,
      ...predictions.test_predictions,
    ];
  }, [predictions]);

  // Shared selection state — lifted here so UncertaintyExplorer rows
  // and PopulationView points can navigate to ObservationView.
  const [selectedObsIndex, setSelectedObsIndex] = useState<number | null>(null);
  const [activeTab, setActiveTab] = useState("observation");

  // Initialize selection to first prediction once data arrives
  const effectiveSelectedIndex =
    selectedObsIndex ?? (allPredictions.length > 0 ? allPredictions[0].index : null);

  const handleSelectObservation = useCallback(
    (index: number) => {
      setSelectedObsIndex(index);
      setActiveTab("observation");
    },
    [],
  );

  // Loading state
  if (isLoading) {
    return (
      <div className="mx-auto max-w-5xl">
        <Card>
          <CardHeader>
            <CardTitle>Results Dashboard</CardTitle>
            <CardDescription>Loading results data...</CardDescription>
          </CardHeader>
          <CardContent>
            <div
              className="h-2 w-full animate-pulse rounded-full bg-muted"
              role="progressbar"
              aria-label="Loading results"
            />
          </CardContent>
        </Card>
      </div>
    );
  }

  // Error state
  if (error) {
    return (
      <div className="mx-auto max-w-5xl">
        <Card>
          <CardHeader>
            <CardTitle>Results Dashboard</CardTitle>
          </CardHeader>
          <CardContent>
            <Alert variant="destructive">
              <AlertTitle>Failed to Load Results</AlertTitle>
              <AlertDescription className="text-sm">
                {error}
              </AlertDescription>
            </Alert>
          </CardContent>
        </Card>
      </div>
    );
  }

  // No data state (shouldn't happen if jobId is valid, but handle gracefully)
  if (!predictions || !featureRelevance) {
    return (
      <div className="mx-auto max-w-5xl">
        <Card>
          <CardHeader>
            <CardTitle>Results Dashboard</CardTitle>
            <CardDescription>
              No results data available for this job.
            </CardDescription>
          </CardHeader>
        </Card>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <Tabs value={activeTab} onValueChange={setActiveTab}>
        <TabsList className="flex-wrap">
          <TabsTrigger value="observation">Observation</TabsTrigger>
          <TabsTrigger value="population">Population</TabsTrigger>
          <TabsTrigger value="uncertainty">Uncertainty</TabsTrigger>
          <TabsTrigger value="threshold">Threshold</TabsTrigger>
          <TabsTrigger value="features">Features</TabsTrigger>
          {isComparison && comparison && (
            <TabsTrigger value="comparison">Comparison</TabsTrigger>
          )}
        </TabsList>

        <TabsContent value="observation">
          <ObservationView
            predictions={allPredictions}
            selectedIndex={effectiveSelectedIndex}
            onSelectObservation={handleSelectObservation}
            jobId={jobId}
          />
        </TabsContent>

        <TabsContent value="population">
          <PopulationView
            trainPredictions={predictions.train_predictions}
            testPredictions={predictions.test_predictions}
            onSelectObservation={handleSelectObservation}
          />
        </TabsContent>

        <TabsContent value="uncertainty">
          <UncertaintyExplorer
            predictions={allPredictions}
            onSelectObservation={handleSelectObservation}
          />
        </TabsContent>

        <TabsContent value="threshold">
          <ThresholdAnalysis predictions={allPredictions} />
        </TabsContent>

        <TabsContent value="features">
          <FeatureRelevance features={featureRelevance.features} />
        </TabsContent>

        {isComparison && comparison && (
          <TabsContent value="comparison">
            <ComparisonView comparison={comparison} />
          </TabsContent>
        )}
      </Tabs>

      {/* Export panel — always visible below the tabs */}
      <ExportPanel jobId={jobId} />
    </div>
  );
}
