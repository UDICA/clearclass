"""Result formatting utilities.

Converts internal result objects (PredictionResult, DiagnosticsSummary,
FeatureRelevance) into the API response schemas. These functions bridge
the gap between the inference layer's output and the API layer's
serialization format.
"""

from src.api.schemas import (
    DiagnosticsResponse,
    FeatureLengthScale,
    FeatureRelevanceResponse,
    ObservationPrediction,
    PredictionResponse,
)
from src.inference.diagnostics import DiagnosticsSummary
from src.inference.feature_relevance import FeatureRelevance, rank_features
from src.models.base import PredictionResult


def format_predictions(
    job_id: str,
    method: str,
    train_result: PredictionResult,
    test_result: PredictionResult,
    train_indices: list[int],
    test_indices: list[int],
    y_train: list[int],
    y_test: list[int],
) -> PredictionResponse:
    """Format PredictionResult objects into an API response.

    Args:
        job_id: The fitting job identifier.
        method: Model method string (full/hsgp).
        train_result: Predictions for training observations.
        test_result: Predictions for test observations.
        train_indices: Original row indices for training set.
        test_indices: Original row indices for test set.
        y_train: True labels for training observations.
        y_test: True labels for test observations.

    Returns:
        PredictionResponse ready for serialization.
    """
    train_obs = _prediction_to_observations(
        train_result, train_indices, y_train, "train"
    )
    test_obs = _prediction_to_observations(
        test_result, test_indices, y_test, "test"
    )

    all_obs = train_obs + test_obs
    n_high_unc = sum(1 for o in all_obs if o.high_uncertainty)
    n_straddle = sum(1 for o in all_obs if o.boundary_straddle)

    return PredictionResponse(
        job_id=job_id,
        method=method,
        train_predictions=train_obs,
        test_predictions=test_obs,
        n_high_uncertainty=n_high_unc,
        n_boundary_straddle=n_straddle,
    )


def format_diagnostics(
    job_id: str,
    method: str,
    diagnostics: DiagnosticsSummary,
    fit_time_seconds: float,
    n_chains: int,
    n_samples_per_chain: int,
) -> DiagnosticsResponse:
    """Format DiagnosticsSummary into an API response.

    Args:
        job_id: The fitting job identifier.
        method: Model method string.
        diagnostics: MCMC diagnostics summary.
        fit_time_seconds: Wall-clock MCMC fitting time.
        n_chains: Number of MCMC chains.
        n_samples_per_chain: Post-warmup draws per chain.

    Returns:
        DiagnosticsResponse ready for serialization.
    """
    return DiagnosticsResponse(
        job_id=job_id,
        method=method,
        rhat=diagnostics.rhat,
        ess_bulk=diagnostics.ess_bulk,
        ess_tail=diagnostics.ess_tail,
        n_divergences=diagnostics.n_divergences,
        warnings=diagnostics.warnings,
        fit_time_seconds=fit_time_seconds,
        n_chains=n_chains,
        n_samples_per_chain=n_samples_per_chain,
    )


def format_feature_relevance(
    job_id: str,
    method: str,
    relevance: FeatureRelevance,
) -> FeatureRelevanceResponse:
    """Format FeatureRelevance into an API response with rankings.

    Args:
        job_id: The fitting job identifier.
        method: Model method string.
        relevance: Feature relevance from ARD length-scales.

    Returns:
        FeatureRelevanceResponse with features sorted by relevance.
    """
    ranking = rank_features(relevance)
    rank_map = {r["feature_index"]: r["rank"] for r in ranking}

    features = []
    for feat in relevance.features:
        features.append(
            FeatureLengthScale(
                feature_index=feat.feature_index,
                feature_name=feat.feature_name,
                mean=feat.mean,
                median=feat.median,
                ci_95_lower=feat.ci_95_lower,
                ci_95_upper=feat.ci_95_upper,
                rank=rank_map[feat.feature_index],
            )
        )

    features.sort(key=lambda f: f.rank)

    return FeatureRelevanceResponse(
        job_id=job_id,
        method=method,
        features=features,
    )


def _prediction_to_observations(
    result: PredictionResult,
    indices: list[int],
    y_values: list[int],
    split_label: str,
) -> list[ObservationPrediction]:
    """Convert a PredictionResult into a list of ObservationPrediction schemas.

    Args:
        result: PredictionResult from the classifier.
        indices: Original row indices.
        y_values: True labels.
        split_label: "train" or "test".

    Returns:
        List of ObservationPrediction objects.
    """
    predictions = []
    for i in range(len(result.posterior_mean)):
        predictions.append(
            ObservationPrediction(
                index=indices[i] if i < len(indices) else i,
                posterior_mean=result.posterior_mean[i],
                posterior_median=result.posterior_median[i],
                ci_50_lower=result.ci_50_lower[i],
                ci_50_upper=result.ci_50_upper[i],
                ci_80_lower=result.ci_80_lower[i],
                ci_80_upper=result.ci_80_upper[i],
                ci_95_lower=result.ci_95_lower[i],
                ci_95_upper=result.ci_95_upper[i],
                high_uncertainty=result.high_uncertainty_flags[i],
                boundary_straddle=result.boundary_straddle_flags[i],
                true_label=y_values[i] if i < len(y_values) else None,
                split=split_label,
            )
        )
    return predictions
