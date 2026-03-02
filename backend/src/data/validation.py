"""Data validation for binary classification datasets.

Validates that a dataset meets the requirements for GP classification:
binary target variable, sufficient numeric features, minimum sample size,
and no degenerate columns.
"""

import pandas as pd
from pydantic import BaseModel


class ValidationResult(BaseModel):
    """Result of dataset validation.

    Attributes:
        kept_columns: Numeric feature columns suitable for modeling.
        dropped_columns: Columns excluded from modeling.
        drop_reasons: Reason each column was dropped (keyed by column name).
        warnings: Human-readable warnings about data quality issues.
        n_rows: Number of rows in the dataset.
        n_features: Number of usable numeric features.
    """

    kept_columns: list[str]
    dropped_columns: list[str]
    drop_reasons: dict[str, str]
    warnings: list[str]
    n_rows: int
    n_features: int


def detect_binary_target(df: pd.DataFrame) -> str:
    """Auto-detect the binary target column in a DataFrame.

    Scans all columns for one that contains exactly the values {0, 1}
    (integer or float). If exactly one such column exists, returns its name.

    Args:
        df: The input DataFrame.

    Returns:
        Name of the detected binary target column.

    Raises:
        ValueError: If zero or more than one binary column is found.
    """
    candidates = []
    for col in df.columns:
        try:
            unique = set(df[col].dropna().unique())
            if unique == {0, 1} or unique == {0.0, 1.0}:
                candidates.append(col)
        except TypeError:
            continue

    if len(candidates) == 0:
        raise ValueError(
            "No binary target column detected. "
            "The dataset must contain a column with exactly two unique values: 0 and 1."
        )
    if len(candidates) > 1:
        raise ValueError(
            f"Multiple binary columns detected: {candidates}. "
            "Please specify which one is the target by providing the 'target_column' field."
        )
    return candidates[0]


def validate_binary_target(series: pd.Series) -> None:
    """Validate that a series contains only binary (0/1) values with no missing data.

    Args:
        series: The target column to validate.

    Raises:
        ValueError: If the series is empty, contains missing values, or is not
            strictly binary (exactly two unique values: 0 and 1).
    """
    if len(series) == 0:
        raise ValueError("Target column is empty.")

    if series.isna().any():
        raise ValueError(
            f"Target column contains {series.isna().sum()} missing value(s). "
            "All target values must be present."
        )

    unique_values = set(series.unique())
    if unique_values != {0, 1}:
        raise ValueError(
            f"Target column must be binary with values {{0, 1}}, "
            f"but found unique values: {sorted(unique_values)}. "
            "Encode your target as 0 (negative) and 1 (positive) before uploading."
        )


def get_numeric_columns(df: pd.DataFrame, exclude: list[str]) -> list[str]:
    """Identify numeric columns in a DataFrame, excluding specified columns.

    Args:
        df: The input DataFrame.
        exclude: Column names to exclude (e.g., the target column).

    Returns:
        List of column names that are numeric and not in the exclude list.
    """
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    return [col for col in numeric_cols if col not in exclude]


def detect_constant_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Find columns with zero variance (all values identical).

    Constant columns carry no information for classification and will cause
    numerical issues in standardization and kernel computation.

    Args:
        df: The input DataFrame.
        columns: Column names to check.

    Returns:
        List of column names that have zero variance.
    """
    return [col for col in columns if df[col].nunique() <= 1]


def validate_dataset(df: pd.DataFrame, target_column: str) -> ValidationResult:
    """Run all validation checks on a dataset and return a structured result.

    Checks performed (in order):
    1. Target column exists in the DataFrame
    2. Minimum row count (at least 20)
    3. Target column is valid binary (0/1, no missing)
    4. At least one numeric feature column exists
    5. Constant columns are detected and excluded

    Args:
        df: The input DataFrame.
        target_column: Name of the binary target column.

    Returns:
        ValidationResult with lists of kept/dropped columns, reasons, and warnings.

    Raises:
        ValueError: If any hard validation constraint is violated (target not found,
            too few rows, invalid target, no numeric features).
    """
    warnings: list[str] = []
    dropped_columns: list[str] = []
    drop_reasons: dict[str, str] = {}

    # Check target column exists
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in the dataset. "
            f"Available columns: {list(df.columns)}"
        )

    # Check minimum rows
    if len(df) < 20:
        raise ValueError(
            f"Dataset has {len(df)} rows, but at least 20 are required "
            "for meaningful Bayesian inference."
        )

    # Validate binary target
    validate_binary_target(df[target_column])

    # Identify numeric features
    numeric_cols = get_numeric_columns(df, exclude=[target_column])

    # Track non-numeric columns that were dropped
    all_feature_cols = [col for col in df.columns if col != target_column]
    non_numeric = [col for col in all_feature_cols if col not in numeric_cols]
    for col in non_numeric:
        dropped_columns.append(col)
        drop_reasons[col] = f"Non-numeric dtype ({df[col].dtype})"
        warnings.append(f"Dropped '{col}': non-numeric column (dtype: {df[col].dtype})")

    # Check minimum features
    if len(numeric_cols) < 1:
        raise ValueError(
            "No numeric feature columns found in the dataset. "
            "GP classification requires at least 1 numeric feature. "
            f"All non-target columns were non-numeric: {non_numeric}"
        )

    # Detect and exclude constant columns
    constant_cols = detect_constant_columns(df, numeric_cols)
    for col in constant_cols:
        dropped_columns.append(col)
        drop_reasons[col] = "Zero variance (constant value)"
        warnings.append(
            f"Dropped '{col}': constant column (all values = {df[col].iloc[0]}). "
            "Zero-variance features cannot be standardized or used in kernel computation."
        )

    kept_columns = [col for col in numeric_cols if col not in constant_cols]

    # Final check: do we still have features after removing constants?
    if len(kept_columns) < 1:
        raise ValueError(
            "No usable numeric features remain after removing constant columns. "
            "GP classification requires at least 1 non-constant numeric feature."
        )

    # Reject features with missing values — GP classification requires complete data
    cols_with_missing = []
    for col in kept_columns:
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            cols_with_missing.append(f"'{col}' ({n_missing} missing)")
    if cols_with_missing:
        raise ValueError(
            "GP classification requires complete data. "
            f"Features with missing values: {', '.join(cols_with_missing)}. "
            "Please remove or impute missing values before uploading."
        )

    return ValidationResult(
        kept_columns=kept_columns,
        dropped_columns=dropped_columns,
        drop_reasons=drop_reasons,
        warnings=warnings,
        n_rows=len(df),
        n_features=len(kept_columns),
    )
