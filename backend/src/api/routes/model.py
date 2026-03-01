"""Model fitting endpoints.

Handles the asynchronous model fitting workflow: accept a fit request,
start MCMC sampling in a background thread, and provide status polling.
CmdStanPy blocks during sampling, so we use threading rather than
asyncio to keep the API responsive.
"""

import logging
import threading
import uuid

import numpy as np
from fastapi import APIRouter, HTTPException

from src.api.schemas import FitMethod, FitRequest, FitStatusResponse, JobStatus
from src.config import settings
from src.data.preprocessing import preprocess
from src.inference.diagnostics import extract_diagnostics
from src.inference.feature_relevance import extract_length_scales
from src.models.base import FitResult
from src.models.comparison import ComparisonResult
from src.models.gp_classifier import GPClassifier
from src.models.hsgp_classifier import HSGPClassifier

logger = logging.getLogger(__name__)

router = APIRouter(tags=["model"])


@router.post("/fit", response_model=FitStatusResponse, status_code=202)
async def start_fitting(request: FitRequest) -> FitStatusResponse:
    """Start an asynchronous model fitting job.

    Validates the dataset reference, selects the appropriate model
    (full GP, HSGP, or both for comparison), and launches MCMC
    sampling in a background thread.

    Args:
        request: Fitting configuration including dataset_id, method, etc.

    Returns:
        FitStatusResponse with the new job_id and initial status.
    """
    from src.api.app import _datasets, _jobs

    # Validate dataset exists
    if request.dataset_id not in _datasets:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{request.dataset_id}' not found. Upload a dataset first.",
        )

    dataset_info = _datasets[request.dataset_id]
    n_rows = len(dataset_info["df"])

    # Validate comparison mode: only allowed for small datasets
    if request.comparison_mode and n_rows >= settings.hsgp_threshold:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Comparison mode requires N < {settings.hsgp_threshold}, "
                f"but dataset has {n_rows} rows. Use HSGP only for large datasets."
            ),
        )

    # Determine method
    method = _resolve_method(request.method, n_rows, request.comparison_mode)

    # Create job
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "status": JobStatus.pending,
        "method_used": method,
        "progress": "Queued for fitting",
        "warnings": [],
        "error": None,
        "dataset_id": request.dataset_id,
        "target_column": request.target_column,
        "train_split": request.train_split,
        "comparison_mode": request.comparison_mode,
        # Results populated when fitting completes
        "train_predictions": None,
        "test_predictions": None,
        "diagnostics": None,
        "feature_relevance": None,
        "comparison_result": None,
        "fit_time_seconds": None,
        "n_chains": None,
        "n_samples_per_chain": None,
        "feature_names": None,
        "train_indices": None,
        "test_indices": None,
        "y_train": None,
        "y_test": None,
    }

    # Start background fitting thread
    thread = threading.Thread(
        target=_run_fitting_job,
        args=(job_id,),
        daemon=True,
    )
    thread.start()

    return FitStatusResponse(
        job_id=job_id,
        status=JobStatus.pending,
        method_used=method,
        progress="Queued for fitting",
    )


@router.get("/fit/{job_id}/status", response_model=FitStatusResponse)
async def get_fit_status(job_id: str) -> FitStatusResponse:
    """Check the status of a model fitting job.

    Args:
        job_id: The job identifier returned by the fit endpoint.

    Returns:
        Current job status with progress info and any warnings.
    """
    from src.api.app import _jobs

    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    job = _jobs[job_id]
    return FitStatusResponse(
        job_id=job_id,
        status=job["status"],
        method_used=job["method_used"],
        progress=job["progress"],
        warnings=job["warnings"],
        error=job["error"],
    )


def _resolve_method(method: FitMethod, n_rows: int, comparison_mode: bool) -> str:
    """Determine which model(s) to fit based on request and dataset size.

    Args:
        method: Requested method (auto/full/hsgp).
        n_rows: Number of observations in the dataset.
        comparison_mode: Whether to run both models.

    Returns:
        String indicating the method: "full", "hsgp", or "comparison".
    """
    if comparison_mode:
        return "comparison"

    if method == FitMethod.auto:
        return "full" if n_rows < settings.hsgp_threshold else "hsgp"
    return method.value


def _run_fitting_job(job_id: str) -> None:
    """Execute model fitting in a background thread.

    Preprocesses the data, fits the selected model(s), extracts
    predictions and diagnostics, and updates the job store with results.

    This function catches all exceptions and stores the error in the
    job state rather than crashing the background thread silently.

    Args:
        job_id: The job identifier to update in the job store.
    """
    from src.api.app import _datasets, _jobs

    job = _jobs[job_id]
    try:
        job["status"] = JobStatus.running
        job["progress"] = "Preprocessing data"

        dataset_info = _datasets[job["dataset_id"]]
        df = dataset_info["df"]
        target_column = job["target_column"]
        feature_columns = dataset_info["column_analysis"].kept_columns

        # Preprocess
        preprocessed = preprocess(
            df=df,
            target_column=target_column,
            feature_columns=feature_columns,
            train_ratio=job["train_split"],
        )

        split = preprocessed.split
        feature_names = preprocessed.feature_columns

        job["feature_names"] = feature_names
        job["train_indices"] = split.train_indices.tolist()
        job["test_indices"] = split.test_indices.tolist()
        job["y_train"] = split.y_train.tolist()
        job["y_test"] = split.y_test.tolist()

        method = job["method_used"]

        if method == "comparison":
            _run_comparison(job, split, feature_names)
        elif method == "full":
            _run_single_model(job, split, feature_names, use_hsgp=False)
        else:  # hsgp
            _run_single_model(job, split, feature_names, use_hsgp=True)

        job["status"] = JobStatus.completed
        job["progress"] = "Fitting complete"
        logger.info("Job %s completed successfully", job_id)

    except Exception as exc:
        logger.error("Job %s failed: %s", job_id, exc, exc_info=True)
        job["status"] = JobStatus.failed
        job["error"] = str(exc)
        job["progress"] = "Fitting failed"


def _run_single_model(
    job: dict,
    split,
    feature_names: list[str],
    use_hsgp: bool,
) -> None:
    """Fit a single classifier and extract all results into the job dict.

    Args:
        job: The mutable job dict to populate with results.
        split: PreprocessedData.split (TrainTestSplit).
        feature_names: Feature column names.
        use_hsgp: If True, use HSGP; otherwise use full GP.
    """
    if use_hsgp:
        job["progress"] = "Fitting HSGP classifier (MCMC sampling)"
        classifier = HSGPClassifier(
            chains=settings.mcmc_chains,
            warmup=settings.mcmc_warmup,
            samples=settings.mcmc_samples,
            m_basis=settings.hsgp_basis_functions,
        )
    else:
        job["progress"] = "Fitting full GP classifier (MCMC sampling)"
        classifier = GPClassifier(
            chains=settings.mcmc_chains,
            warmup=settings.mcmc_warmup,
            samples=settings.mcmc_samples,
        )

    fit_result: FitResult = classifier.fit(
        X_train=split.X_train,
        y_train=split.y_train,
        X_test=split.X_test,
    )

    job["progress"] = "Extracting predictions and diagnostics"

    job["train_predictions"] = classifier.predict_train()
    job["test_predictions"] = classifier.predict_test()
    job["diagnostics"] = extract_diagnostics(fit_result.inference_data)
    job["feature_relevance"] = extract_length_scales(
        fit_result.inference_data, feature_names
    )
    job["fit_time_seconds"] = fit_result.fit_time_seconds
    job["n_chains"] = fit_result.n_chains
    job["n_samples_per_chain"] = fit_result.n_samples_per_chain
    job["warnings"] = job["diagnostics"].warnings


def _run_comparison(
    job: dict,
    split,
    feature_names: list[str],
) -> None:
    """Fit both GP and HSGP for comparison and populate the job dict.

    Args:
        job: The mutable job dict to populate with results.
        split: PreprocessedData.split (TrainTestSplit).
        feature_names: Feature column names.
    """
    job["progress"] = "Running comparison: fitting full GP and HSGP"

    gp = GPClassifier(
        chains=settings.mcmc_chains,
        warmup=settings.mcmc_warmup,
        samples=settings.mcmc_samples,
    )
    hsgp = HSGPClassifier(
        chains=settings.mcmc_chains,
        warmup=settings.mcmc_warmup,
        samples=settings.mcmc_samples,
        m_basis=settings.hsgp_basis_functions,
    )

    # Fit GP first to capture its FitResult for diagnostics
    job["progress"] = "Running comparison: fitting full GP"
    gp_fit: FitResult = gp.fit(
        X_train=split.X_train,
        y_train=split.y_train,
        X_test=split.X_test,
    )

    job["progress"] = "Running comparison: fitting HSGP"
    hsgp.fit(
        X_train=split.X_train,
        y_train=split.y_train,
        X_test=split.X_test,
    )

    # Build comparison result from the fitted classifiers
    gp_train = gp.predict_train()
    gp_test = gp.predict_test()
    hsgp_train = hsgp.predict_train()
    hsgp_test = hsgp.predict_test()

    gp_means = np.array(gp_train.posterior_mean)
    hsgp_means = np.array(hsgp_train.posterior_mean)
    rmse = float(np.sqrt(np.mean((gp_means - hsgp_means) ** 2)))
    mean_abs_diff = float(np.mean(np.abs(gp_means - hsgp_means)))

    # Per-observation CI overlap
    gp_ci_lower = np.array(gp_train.ci_95_lower)
    gp_ci_upper = np.array(gp_train.ci_95_upper)
    hsgp_ci_lower = np.array(hsgp_train.ci_95_lower)
    hsgp_ci_upper = np.array(hsgp_train.ci_95_upper)

    per_obs = []
    ci_overlaps = []
    for i in range(len(gp_means)):
        inter_lo = max(gp_ci_lower[i], hsgp_ci_lower[i])
        inter_hi = min(gp_ci_upper[i], hsgp_ci_upper[i])
        inter_len = max(0.0, inter_hi - inter_lo)
        union_lo = min(gp_ci_lower[i], hsgp_ci_lower[i])
        union_hi = max(gp_ci_upper[i], hsgp_ci_upper[i])
        union_len = union_hi - union_lo
        overlap = 1.0 if union_len <= 0.0 else inter_len / union_len
        ci_overlaps.append(overlap)
        per_obs.append({
            "observation_index": i,
            "gp_posterior_mean": float(gp_means[i]),
            "hsgp_posterior_mean": float(hsgp_means[i]),
            "absolute_diff": float(abs(gp_means[i] - hsgp_means[i])),
            "ci_95_overlap": overlap,
        })

    comparison = ComparisonResult(
        gp_predictions=gp_train,
        hsgp_predictions=hsgp_train,
        gp_predictions_test=gp_test,
        hsgp_predictions_test=hsgp_test,
        rmse_posterior_means=rmse,
        mean_ci_overlap=float(np.mean(ci_overlaps)),
        mean_absolute_diff=mean_abs_diff,
        per_observation=per_obs,
    )

    job["comparison_result"] = comparison

    # Use the GP results as the primary predictions for the results endpoints
    job["train_predictions"] = gp_train
    job["test_predictions"] = gp_test
    job["fit_time_seconds"] = gp_fit.fit_time_seconds
    job["n_chains"] = gp_fit.n_chains
    job["n_samples_per_chain"] = gp_fit.n_samples_per_chain

    # Use the GP's FitResult.inference_data (public API, not private attribute)
    job["diagnostics"] = extract_diagnostics(gp_fit.inference_data)
    job["feature_relevance"] = extract_length_scales(
        gp_fit.inference_data, feature_names
    )
    job["warnings"] = job["diagnostics"].warnings
