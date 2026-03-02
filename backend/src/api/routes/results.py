"""Results endpoints for predictions, diagnostics, and feature relevance.

Serves the output of completed fitting jobs. All endpoints check that
the requested job exists and has completed before returning results —
returns 409 (Conflict) if the job is still running, and 404 if the
job does not exist.
"""

import logging

import numpy as np
from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    ComparisonMetrics,
    ComparisonResponse,
    DiagnosticsResponse,
    FeatureLengthScale,
    FeatureRelevanceResponse,
    ObservationPrediction,
    PosteriorSamplesResponse,
    PredictionResponse,
)
from src.api.routes import get_completed_job
from src.inference.feature_relevance import rank_features

logger = logging.getLogger(__name__)

router = APIRouter(tags=["results"])


def _build_observation_predictions(
    prediction_result,
    indices: list[int],
    y_values: list[int],
    split_label: str,
) -> list[ObservationPrediction]:
    """Convert a PredictionResult into a list of ObservationPrediction schemas.

    Args:
        prediction_result: PredictionResult from the classifier.
        indices: Original row indices for these observations.
        y_values: True labels for these observations.
        split_label: Either "train" or "test".

    Returns:
        List of ObservationPrediction objects.
    """
    predictions = []
    for i in range(len(prediction_result.posterior_mean)):
        predictions.append(
            ObservationPrediction(
                index=indices[i] if i < len(indices) else i,
                posterior_mean=prediction_result.posterior_mean[i],
                posterior_median=prediction_result.posterior_median[i],
                ci_50_lower=prediction_result.ci_50_lower[i],
                ci_50_upper=prediction_result.ci_50_upper[i],
                ci_80_lower=prediction_result.ci_80_lower[i],
                ci_80_upper=prediction_result.ci_80_upper[i],
                ci_95_lower=prediction_result.ci_95_lower[i],
                ci_95_upper=prediction_result.ci_95_upper[i],
                high_uncertainty=prediction_result.high_uncertainty_flags[i],
                boundary_straddle=prediction_result.boundary_straddle_flags[i],
                true_label=y_values[i] if i < len(y_values) else None,
                split=split_label,
            )
        )
    return predictions


def _build_prediction_response(
    job_id: str,
    method: str,
    job: dict,
    train_preds=None,
    test_preds=None,
) -> PredictionResponse:
    """Build a PredictionResponse from job results.

    Args:
        job_id: The job identifier.
        method: Model method string.
        job: The job dict.
        train_preds: Override for train predictions (used in comparison).
        test_preds: Override for test predictions (used in comparison).

    Returns:
        PredictionResponse with all observation predictions.
    """
    train_result = train_preds or job["train_predictions"]
    test_result = test_preds or job["test_predictions"]

    train_obs = _build_observation_predictions(
        train_result,
        job.get("train_indices", []),
        job.get("y_train", []),
        "train",
    )
    test_obs = _build_observation_predictions(
        test_result,
        job.get("test_indices", []),
        job.get("y_test", []),
        "test",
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


@router.get("/results/{job_id}/predictions", response_model=PredictionResponse)
async def get_predictions(job_id: str) -> PredictionResponse:
    """Get per-observation predictions with credible intervals.

    Args:
        job_id: The fitting job identifier.

    Returns:
        Predictions for all train and test observations.
    """
    job = get_completed_job(job_id)
    return _build_prediction_response(
        job_id=job_id,
        method=job["method_used"],
        job=job,
    )


@router.get("/results/{job_id}/diagnostics", response_model=DiagnosticsResponse)
async def get_diagnostics(job_id: str) -> DiagnosticsResponse:
    """Get MCMC diagnostics for the fitted model.

    Args:
        job_id: The fitting job identifier.

    Returns:
        Diagnostics including Rhat, ESS, divergences, and warnings.
    """
    job = get_completed_job(job_id)
    diag = job["diagnostics"]

    return DiagnosticsResponse(
        job_id=job_id,
        method=job["method_used"],
        rhat=diag.rhat,
        ess_bulk=diag.ess_bulk,
        ess_tail=diag.ess_tail,
        n_divergences=diag.n_divergences,
        warnings=diag.warnings,
        fit_time_seconds=job["fit_time_seconds"],
        n_chains=job["n_chains"],
        n_samples_per_chain=job["n_samples_per_chain"],
    )


@router.get("/results/{job_id}/feature-relevance", response_model=FeatureRelevanceResponse)
async def get_feature_relevance(job_id: str) -> FeatureRelevanceResponse:
    """Get feature relevance from ARD length-scale posteriors.

    Features are ranked by relevance: shorter length-scale = more
    informative for the classification.

    Args:
        job_id: The fitting job identifier.

    Returns:
        Per-feature length-scale posteriors sorted by relevance.
    """
    job = get_completed_job(job_id)
    relevance = job["feature_relevance"]
    ranking = rank_features(relevance)

    # Build a rank lookup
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

    # Sort by rank
    features.sort(key=lambda f: f.rank)

    return FeatureRelevanceResponse(
        job_id=job_id,
        method=job["method_used"],
        features=features,
    )


@router.get("/results/{job_id}/comparison", response_model=ComparisonResponse)
async def get_comparison(job_id: str) -> ComparisonResponse:
    """Get side-by-side comparison of full GP and HSGP results.

    Only available for jobs that were run with comparison_mode=True.

    Args:
        job_id: The fitting job identifier.

    Returns:
        Comparison metrics and predictions from both models.
    """
    job = get_completed_job(job_id)

    if job["method_used"] != "comparison" or job.get("comparison_result") is None:
        raise HTTPException(
            status_code=400,
            detail="Comparison results are only available for jobs run with comparison_mode=True.",
        )

    comp = job["comparison_result"]

    gp_response = _build_prediction_response(
        job_id=job_id,
        method="full",
        job=job,
        train_preds=comp.gp_predictions,
        test_preds=comp.gp_predictions_test,
    )
    hsgp_response = _build_prediction_response(
        job_id=job_id,
        method="hsgp",
        job=job,
        train_preds=comp.hsgp_predictions,
        test_preds=comp.hsgp_predictions_test,
    )

    return ComparisonResponse(
        job_id=job_id,
        metrics=ComparisonMetrics(
            rmse_posterior_means=comp.rmse_posterior_means,
            mean_ci_overlap=comp.mean_ci_overlap,
            mean_absolute_diff=comp.mean_absolute_diff,
        ),
        gp_predictions=gp_response,
        hsgp_predictions=hsgp_response,
    )


@router.get(
    "/results/{job_id}/posterior-samples/{obs_index}",
    response_model=PosteriorSamplesResponse,
)
async def get_posterior_samples(job_id: str, obs_index: int) -> PosteriorSamplesResponse:
    """Get the full posterior predictive samples for a single observation.

    Looks up the observation by its original row index in the dataset.
    Searches train indices first, then test indices.

    Args:
        job_id: The fitting job identifier.
        obs_index: Original row index of the observation in the dataset.

    Returns:
        Posterior samples for P(y=1|x) at this observation.

    Raises:
        HTTPException: 404 if job or observation not found, 409 if job not completed.
    """
    job = get_completed_job(job_id)

    train_indices = job.get("train_indices", [])
    test_indices = job.get("test_indices", [])

    # Search train set first
    if obs_index in train_indices:
        pos = train_indices.index(obs_index)
        prediction_result = job["train_predictions"]
        split = "train"
    elif obs_index in test_indices:
        pos = test_indices.index(obs_index)
        prediction_result = job["test_predictions"]
        split = "test"
    else:
        raise HTTPException(
            status_code=404,
            detail=f"Observation index {obs_index} not found in job '{job_id}'. "
            f"This job has {len(train_indices)} train and "
            f"{len(test_indices)} test observations.",
        )

    samples_array = prediction_result.posterior_samples
    if not isinstance(samples_array, np.ndarray):
        raise HTTPException(
            status_code=500,
            detail="Posterior samples are not available for this job.",
        )

    samples = samples_array[:, pos].tolist()

    return PosteriorSamplesResponse(
        job_id=job_id,
        obs_index=obs_index,
        split=split,
        samples=samples,
        n_samples=len(samples),
    )
