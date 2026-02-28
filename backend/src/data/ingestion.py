"""Data ingestion for binary classification datasets.

Handles CSV loading, column type analysis, and orchestration of the full
ingestion pipeline: load -> validate -> analyze -> return structured result.
"""

from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from src.data.validation import validate_binary_target, validate_dataset


class ColumnAnalysis(BaseModel):
    """Report on which columns were kept and which were dropped, with reasons.

    Attributes:
        target_column: Name of the binary target column.
        kept_columns: Numeric feature columns suitable for modeling.
        dropped_columns: Columns excluded from modeling.
        drop_reasons: Reason each column was dropped (keyed by column name).
        warnings: Human-readable notes about the column analysis.
    """

    target_column: str
    kept_columns: list[str]
    dropped_columns: list[str]
    drop_reasons: dict[str, str]
    warnings: list[str]


class IngestedData(BaseModel):
    """Result of the full ingestion pipeline.

    Attributes:
        df: The loaded DataFrame (all columns, unmodified).
        target_column: Name of the binary target column.
        feature_columns: Numeric feature columns to use for modeling.
        column_analysis: Detailed column-level analysis report.
        n_rows: Number of rows in the dataset.
        n_features: Number of usable numeric features.
    """

    model_config = {"arbitrary_types_allowed": True}

    df: pd.DataFrame
    target_column: str
    feature_columns: list[str]
    column_analysis: ColumnAnalysis
    n_rows: int
    n_features: int


def load_csv(file_path: Path) -> pd.DataFrame:
    """Load a CSV file into a DataFrame.

    Args:
        file_path: Path to the CSV file.

    Returns:
        The loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is empty (no data rows).
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    df = pd.read_csv(file_path)

    if len(df) == 0:
        raise ValueError(
            f"File '{file_path.name}' is empty (contains headers but no data rows)."
        )

    return df


def analyze_columns(df: pd.DataFrame, target_column: str) -> ColumnAnalysis:
    """Analyze DataFrame columns for suitability in GP classification.

    Validates the target column and categorizes all other columns as kept
    (numeric, non-constant) or dropped (non-numeric or constant), with reasons.

    Args:
        df: The input DataFrame.
        target_column: Name of the binary target column.

    Returns:
        ColumnAnalysis with kept/dropped columns and reasons.

    Raises:
        ValueError: If target column is invalid or no numeric features exist.
    """
    # Delegate to validate_dataset, which runs all checks
    validation = validate_dataset(df, target_column)

    return ColumnAnalysis(
        target_column=target_column,
        kept_columns=validation.kept_columns,
        dropped_columns=validation.dropped_columns,
        drop_reasons=validation.drop_reasons,
        warnings=validation.warnings,
    )


def ingest_dataset(file_path: Path, target_column: str) -> IngestedData:
    """Load, validate, and analyze a dataset for GP classification.

    This is the main entry point for the ingestion pipeline. It orchestrates:
    1. Loading the CSV file
    2. Validating the target and features
    3. Producing a structured analysis of which columns are usable

    Args:
        file_path: Path to the CSV file.
        target_column: Name of the binary target column.

    Returns:
        IngestedData containing the DataFrame, feature list, and analysis.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the data fails validation (empty file, invalid target,
            no numeric features, etc.).
    """
    df = load_csv(file_path)
    analysis = analyze_columns(df, target_column)

    return IngestedData(
        df=df,
        target_column=target_column,
        feature_columns=analysis.kept_columns,
        column_analysis=analysis,
        n_rows=len(df),
        n_features=len(analysis.kept_columns),
    )
