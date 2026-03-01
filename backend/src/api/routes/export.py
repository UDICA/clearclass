"""Export endpoints for downloading results as CSV or markdown.

Provides downloadable formats of the model results — CSV for
per-observation predictions (suitable for further analysis in Excel
or pandas), and markdown for a human-readable model summary.
"""

import logging

from fastapi import APIRouter

from src.api.routes import get_completed_job
from src.api.schemas import ExportResponse
from src.utils.export import generate_csv_export, generate_markdown_export

logger = logging.getLogger(__name__)

router = APIRouter(tags=["export"])


@router.get("/export/{job_id}/csv", response_model=ExportResponse)
async def export_csv(job_id: str) -> ExportResponse:
    """Export per-observation predictions as CSV.

    Each row contains the original observation index, true label,
    train/test split, posterior mean/median, credible intervals,
    and uncertainty flags.

    Args:
        job_id: The fitting job identifier.

    Returns:
        ExportResponse with CSV content.
    """
    job = get_completed_job(job_id)

    csv_content = generate_csv_export(
        train_predictions=job["train_predictions"],
        test_predictions=job["test_predictions"],
        train_indices=job.get("train_indices", []),
        test_indices=job.get("test_indices", []),
        y_train=job.get("y_train", []),
        y_test=job.get("y_test", []),
    )

    return ExportResponse(
        content=csv_content,
        content_type="text/csv",
        filename=f"clearclass_predictions_{job_id[:8]}.csv",
    )


@router.get("/export/{job_id}/markdown", response_model=ExportResponse)
async def export_markdown(job_id: str) -> ExportResponse:
    """Export model summary as markdown.

    Includes method used, MCMC diagnostics, feature relevance ranking,
    and high-level prediction statistics.

    Args:
        job_id: The fitting job identifier.

    Returns:
        ExportResponse with markdown content.
    """
    job = get_completed_job(job_id)

    md_content = generate_markdown_export(
        method=job["method_used"],
        diagnostics=job["diagnostics"],
        feature_relevance=job["feature_relevance"],
        train_predictions=job["train_predictions"],
        test_predictions=job["test_predictions"],
        fit_time_seconds=job.get("fit_time_seconds", 0.0),
        n_chains=job.get("n_chains", 0),
        n_samples_per_chain=job.get("n_samples_per_chain", 0),
    )

    return ExportResponse(
        content=md_content,
        content_type="text/markdown",
        filename=f"clearclass_summary_{job_id[:8]}.md",
    )
