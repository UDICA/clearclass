"""Upload and demo data endpoints.

Handles CSV file uploads and the demo data loader. Validates the
uploaded data, runs column analysis, and stores the result in the
in-memory dataset store for subsequent fitting requests.
"""

import io
import logging
import uuid
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Form, HTTPException, UploadFile

from src.api.schemas import ColumnInfo, DatasetStats, UploadResponse
from src.data.ingestion import analyze_columns, load_csv
from src.data.validation import detect_binary_target, validate_dataset

logger = logging.getLogger(__name__)

router = APIRouter(tags=["upload"])

# Path to sample data, relative to this source file
_SAMPLE_DATA_PATH = Path(__file__).resolve().parents[4] / "sample-data" / "churn_demo.csv"


@router.post("/upload", response_model=UploadResponse)
async def upload_csv(
    file: UploadFile,
    target_column: str | None = Form(None),
) -> UploadResponse:
    """Upload a CSV dataset for classification.

    Reads the uploaded file, validates it against the requirements for
    GP classification (binary target, numeric features, minimum size),
    and returns a structured analysis of which columns were kept/dropped.

    If target_column is not provided, auto-detects the binary column.

    Args:
        file: The uploaded CSV file.
        target_column: Name of the binary target column (auto-detected if omitted).

    Returns:
        UploadResponse with dataset_id, column analysis, and basic stats.
    """
    # Read file contents
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    if len(df) == 0:
        raise HTTPException(status_code=400, detail="CSV file contains no data rows.")

    # Auto-detect target column if not provided
    if target_column is None:
        try:
            target_column = detect_binary_target(df)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Validate and analyze
    try:
        validation = validate_dataset(df, target_column)
        analysis = analyze_columns(df, target_column)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Store in memory
    dataset_id = str(uuid.uuid4())
    from src.api.app import _datasets
    _datasets[dataset_id] = {
        "df": df,
        "target_column": target_column,
        "column_analysis": analysis,
        "validation": validation,
    }

    # Compute class balance
    class_balance = float(df[target_column].mean())

    logger.info(
        "Dataset uploaded: id=%s, rows=%d, features=%d",
        dataset_id, validation.n_rows, validation.n_features,
    )

    return UploadResponse(
        dataset_id=dataset_id,
        columns=ColumnInfo(
            target_column=target_column,
            kept_columns=analysis.kept_columns,
            dropped_columns=analysis.dropped_columns,
            drop_reasons=analysis.drop_reasons,
            warnings=analysis.warnings,
        ),
        stats=DatasetStats(
            n_rows=validation.n_rows,
            n_features=validation.n_features,
            class_balance=class_balance,
        ),
    )


@router.get("/demo/load", response_model=UploadResponse)
async def load_demo_data() -> UploadResponse:
    """Load the sample churn dataset for demo purposes.

    Reads the pre-packaged churn_demo.csv, validates it, and stores it
    in memory just like a regular upload. Returns the same response
    format so the frontend can treat it identically.

    Returns:
        UploadResponse with the churn dataset analysis.
    """
    if not _SAMPLE_DATA_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail="Sample data file not found. Ensure churn_demo.csv is in sample-data/.",
        )

    target_column = "churned"
    df = load_csv(_SAMPLE_DATA_PATH)

    try:
        validation = validate_dataset(df, target_column)
        analysis = analyze_columns(df, target_column)
    except ValueError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Sample data validation failed: {exc}",
        ) from exc

    dataset_id = str(uuid.uuid4())
    from src.api.app import _datasets
    _datasets[dataset_id] = {
        "df": df,
        "target_column": target_column,
        "column_analysis": analysis,
        "validation": validation,
    }

    class_balance = float(df[target_column].mean())

    return UploadResponse(
        dataset_id=dataset_id,
        columns=ColumnInfo(
            target_column=target_column,
            kept_columns=analysis.kept_columns,
            dropped_columns=analysis.dropped_columns,
            drop_reasons=analysis.drop_reasons,
            warnings=analysis.warnings,
        ),
        stats=DatasetStats(
            n_rows=validation.n_rows,
            n_features=validation.n_features,
            class_balance=class_balance,
        ),
    )
