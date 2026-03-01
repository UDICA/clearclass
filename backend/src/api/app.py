"""FastAPI application for the ClearClass backend.

Sets up the ASGI application with CORS middleware and includes all
route modules. Also provides the in-memory stores for uploaded datasets
and fitting jobs — these are module-level dicts suitable for a
single-server deployment.
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import export, model, results, upload
from src.config import settings

logger = logging.getLogger(__name__)

# In-memory stores. For a single-server deployment, module-level dicts
# are sufficient. A production deployment would use Redis or a database.

# Maps dataset_id -> {"df": DataFrame, "target_column": str, "column_analysis": ..., ...}
_datasets: dict[str, dict] = {}

# Maps job_id -> {"status": JobStatus, "method_used": str, "train_predictions": ..., ...}
_jobs: dict[str, dict] = {}

app = FastAPI(
    title="ClearClass",
    description="Binary classification with uncertainty you can actually use",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include route modules — all under /api prefix
app.include_router(upload.router, prefix="/api")
app.include_router(model.router, prefix="/api")
app.include_router(results.router, prefix="/api")
app.include_router(export.router, prefix="/api")


@app.get("/api/health")
async def health_check() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}
