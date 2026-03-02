"""Pydantic request and response schemas for the ClearClass API.

Defines the data contracts between the frontend and backend. All API
endpoints serialize/deserialize through these models, ensuring type
safety and automatic documentation in the OpenAPI spec.
"""

from enum import StrEnum

from pydantic import BaseModel, Field

# --- Enums ---


class FitMethod(StrEnum):
    """Model selection method for the fitting request.

    Attributes:
        auto: Automatically select based on dataset size.
        full: Force full GP (exact posterior, O(N^3)).
        hsgp: Force HSGP approximation (O(N) with basis functions).
    """

    auto = "auto"
    full = "full"
    hsgp = "hsgp"


class JobStatus(StrEnum):
    """Status of an asynchronous model fitting job.

    Attributes:
        pending: Job created but not yet started.
        running: MCMC sampling is in progress.
        completed: Fitting finished successfully.
        failed: Fitting failed with an error.
    """

    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


# --- Column Analysis (shared by upload and demo responses) ---


class ColumnInfo(BaseModel):
    """Summary of columns kept and dropped during validation.

    Attributes:
        target_column: Name of the binary target column.
        kept_columns: Numeric feature columns retained for modeling.
        dropped_columns: Columns excluded from modeling.
        drop_reasons: Reason each column was dropped.
        warnings: Data quality warnings.
    """

    target_column: str
    kept_columns: list[str]
    dropped_columns: list[str]
    drop_reasons: dict[str, str]
    warnings: list[str]


class DatasetStats(BaseModel):
    """Basic statistics about the uploaded dataset.

    Attributes:
        n_rows: Total number of observations.
        n_features: Number of usable numeric features.
        class_balance: Proportion of positive class (target=1).
    """

    n_rows: int
    n_features: int
    class_balance: float


# --- Upload ---


class UploadResponse(BaseModel):
    """Response from the upload endpoint.

    Returns column analysis results and basic dataset statistics so
    the user can review which columns were kept/dropped before fitting.

    Attributes:
        dataset_id: Unique identifier for this uploaded dataset.
        columns: Column analysis showing kept/dropped columns.
        stats: Basic dataset statistics.
    """

    dataset_id: str
    columns: ColumnInfo
    stats: DatasetStats


# --- Fit Request/Status ---


class FitRequest(BaseModel):
    """Request to start a model fitting job.

    Attributes:
        dataset_id: ID of the previously uploaded dataset.
        target_column: Name of the binary target column.
        method: Model selection method (auto/full/hsgp).
        comparison_mode: If True, run both full GP and HSGP side-by-side.
            Only available when N < hsgp_threshold.
        train_split: Fraction of data used for training.
    """

    dataset_id: str
    target_column: str
    method: FitMethod = FitMethod.auto
    comparison_mode: bool = False
    train_split: float = Field(default=0.8, gt=0.0, lt=1.0)


class FitStatusResponse(BaseModel):
    """Status of a model fitting job.

    Attributes:
        job_id: Unique identifier for this fitting job.
        status: Current job status.
        method_used: Which model was actually fitted (full/hsgp/comparison).
        progress: Human-readable progress message.
        warnings: Any warnings from fitting (divergences, low ESS, etc.).
        error: Error message if the job failed.
    """

    job_id: str
    status: JobStatus
    method_used: str | None = None
    progress: str = ""
    warnings: list[str] = []
    error: str | None = None


# --- Prediction Results ---


class ObservationPrediction(BaseModel):
    """Prediction for a single observation.

    Attributes:
        index: Original row index in the dataset.
        posterior_mean: Mean of the posterior predictive P(y=1|x).
        posterior_median: Median of the posterior predictive.
        ci_50_lower: Lower bound of the 50% credible interval.
        ci_50_upper: Upper bound of the 50% credible interval.
        ci_80_lower: Lower bound of the 80% credible interval.
        ci_80_upper: Upper bound of the 80% credible interval.
        ci_95_lower: Lower bound of the 95% credible interval.
        ci_95_upper: Upper bound of the 95% credible interval.
        high_uncertainty: True if the 95% CI width exceeds 0.4.
        boundary_straddle: True if the 95% CI straddles the 0.5 boundary.
        true_label: Actual class label (if available).
        split: Whether this observation is in train or test set.
    """

    index: int
    posterior_mean: float
    posterior_median: float
    ci_50_lower: float
    ci_50_upper: float
    ci_80_lower: float
    ci_80_upper: float
    ci_95_lower: float
    ci_95_upper: float
    high_uncertainty: bool
    boundary_straddle: bool
    true_label: int | None = None
    split: str = "train"


class PredictionResponse(BaseModel):
    """Per-observation predictions with credible intervals.

    Attributes:
        job_id: ID of the fitting job that produced these predictions.
        method: Model that produced these predictions (full/hsgp).
        train_predictions: Predictions for training observations.
        test_predictions: Predictions for test observations.
        n_high_uncertainty: Count of high-uncertainty observations.
        n_boundary_straddle: Count of boundary-straddling observations.
    """

    job_id: str
    method: str
    train_predictions: list[ObservationPrediction]
    test_predictions: list[ObservationPrediction]
    n_high_uncertainty: int
    n_boundary_straddle: int


class PosteriorSamplesResponse(BaseModel):
    """Full posterior samples for a single observation.

    Used by the frontend to render a histogram or density plot of
    P(y=1|x) for one selected observation. The samples come directly
    from the MCMC posterior predictive distribution.

    Attributes:
        job_id: ID of the fitting job.
        obs_index: Original row index of the observation.
        split: Whether this observation is in the train or test set.
        samples: Posterior predictive samples for P(y=1|x).
        n_samples: Number of posterior samples returned.
    """

    job_id: str
    obs_index: int
    split: str
    samples: list[float]
    n_samples: int


# --- Diagnostics ---


class DiagnosticsResponse(BaseModel):
    """MCMC diagnostics summary for a fitted model.

    Attributes:
        job_id: ID of the fitting job.
        method: Model that was fitted (full/hsgp).
        rhat: Rhat convergence statistic per parameter.
        ess_bulk: Bulk effective sample size per parameter.
        ess_tail: Tail effective sample size per parameter.
        n_divergences: Total divergent transitions.
        warnings: Human-readable diagnostic warnings.
        fit_time_seconds: Wall-clock time for MCMC sampling.
        n_chains: Number of MCMC chains that were run.
        n_samples_per_chain: Post-warmup draws per chain.
    """

    job_id: str
    method: str
    rhat: dict[str, float]
    ess_bulk: dict[str, float]
    ess_tail: dict[str, float]
    n_divergences: int
    warnings: list[str]
    fit_time_seconds: float
    n_chains: int
    n_samples_per_chain: int


# --- Feature Relevance ---


class FeatureLengthScale(BaseModel):
    """Posterior summary for a single feature's ARD length-scale.

    Attributes:
        feature_index: Position of this feature in the data matrix.
        feature_name: Human-readable name.
        mean: Posterior mean of the length-scale.
        median: Posterior median of the length-scale.
        ci_95_lower: Lower bound of the 95% CI.
        ci_95_upper: Upper bound of the 95% CI.
        rank: Relevance rank (1 = most relevant).
    """

    feature_index: int
    feature_name: str
    mean: float
    median: float
    ci_95_lower: float
    ci_95_upper: float
    rank: int


class FeatureRelevanceResponse(BaseModel):
    """Feature relevance from ARD length-scale posteriors.

    Shorter length-scales indicate more relevant features — the model
    says the classification function varies more rapidly along that
    feature dimension.

    Attributes:
        job_id: ID of the fitting job.
        method: Model that was fitted (full/hsgp).
        features: Per-feature length-scale posteriors, sorted by relevance.
    """

    job_id: str
    method: str
    features: list[FeatureLengthScale]


# --- Comparison ---


class ComparisonMetrics(BaseModel):
    """Aggregate metrics comparing full GP and HSGP on the same data.

    Attributes:
        rmse_posterior_means: RMSE between posterior means of the two models.
        mean_ci_overlap: Mean overlap of 95% CIs (1.0 = perfect).
        mean_absolute_diff: Mean absolute difference of posterior means.
    """

    rmse_posterior_means: float
    mean_ci_overlap: float
    mean_absolute_diff: float


class ComparisonResponse(BaseModel):
    """Side-by-side comparison of full GP and HSGP results.

    Attributes:
        job_id: ID of the fitting job.
        metrics: Aggregate comparison metrics.
        gp_predictions: Predictions from the full GP.
        hsgp_predictions: Predictions from the HSGP.
    """

    job_id: str
    metrics: ComparisonMetrics
    gp_predictions: PredictionResponse
    hsgp_predictions: PredictionResponse


# --- Export ---


class ExportResponse(BaseModel):
    """Export result containing generated content.

    Attributes:
        content: The exported content (CSV string or markdown string).
        content_type: MIME type of the content.
        filename: Suggested filename for the download.
    """

    content: str
    content_type: str
    filename: str
