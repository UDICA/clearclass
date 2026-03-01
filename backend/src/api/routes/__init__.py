"""API route modules for the ClearClass backend."""

from fastapi import HTTPException

from src.api.schemas import JobStatus


def get_completed_job(job_id: str) -> dict:
    """Retrieve a job and verify it exists and is completed.

    Args:
        job_id: The job identifier.

    Returns:
        The job dict.

    Raises:
        HTTPException: 404 if job not found, 409 if not yet completed or failed.
    """
    from src.api.app import _jobs

    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    job = _jobs[job_id]

    if job["status"] == JobStatus.failed:
        raise HTTPException(
            status_code=409,
            detail=f"Job '{job_id}' failed: {job.get('error', 'Unknown error')}",
        )

    if job["status"] != JobStatus.completed:
        raise HTTPException(
            status_code=409,
            detail=f"Job '{job_id}' is not ready (status: {job['status'].value}). "
            "Poll /api/fit/{job_id}/status until completed.",
        )

    return job
