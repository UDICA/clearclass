"""Tests for the data validation module."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.validation import (
    ValidationResult,
    detect_constant_columns,
    get_numeric_columns,
    validate_binary_target,
    validate_dataset,
)


class TestValidateBinaryTarget:
    """Tests for validate_binary_target."""

    def test_validate_binary_target_valid(self):
        """Column with only 0/1 values passes validation."""
        series = pd.Series([0, 1, 1, 0, 1, 0, 0, 1])
        # Should not raise
        validate_binary_target(series)

    def test_validate_binary_target_valid_int_types(self):
        """Column with integer 0/1 values of various int dtypes passes."""
        for dtype in [np.int32, np.int64, np.float64]:
            series = pd.Series([0, 1, 1, 0], dtype=dtype)
            validate_binary_target(series)

    def test_validate_binary_target_invalid_three_classes(self):
        """Column with 3+ unique values raises ValueError."""
        series = pd.Series([0, 1, 2, 0, 1])
        with pytest.raises(ValueError, match="binary"):
            validate_binary_target(series)

    def test_validate_binary_target_invalid_non_binary_values(self):
        """Column with values other than 0 and 1 raises ValueError."""
        series = pd.Series([1, 2, 1, 2])
        with pytest.raises(ValueError, match="binary"):
            validate_binary_target(series)

    def test_validate_binary_target_missing_values(self):
        """Column with NaN values raises ValueError."""
        series = pd.Series([0, 1, np.nan, 0, 1])
        with pytest.raises(ValueError, match="missing"):
            validate_binary_target(series)

    def test_validate_binary_target_all_same_class(self):
        """Column with only one class raises ValueError."""
        series = pd.Series([0, 0, 0, 0])
        with pytest.raises(ValueError, match="binary"):
            validate_binary_target(series)

    def test_validate_binary_target_empty(self):
        """Empty series raises ValueError."""
        series = pd.Series([], dtype=float)
        with pytest.raises(ValueError):
            validate_binary_target(series)


class TestGetNumericColumns:
    """Tests for get_numeric_columns."""

    def test_validate_numeric_columns(self):
        """Returns list of numeric column names."""
        df = pd.DataFrame({
            "age": [25, 30, 35],
            "salary": [50000.0, 60000.0, 70000.0],
            "name": ["Alice", "Bob", "Charlie"],
            "target": [0, 1, 0],
        })
        result = get_numeric_columns(df, exclude=["target"])
        assert set(result) == {"age", "salary"}

    def test_get_numeric_columns_no_exclude(self):
        """Returns all numeric columns when nothing is excluded."""
        df = pd.DataFrame({
            "a": [1, 2, 3],
            "b": [4.0, 5.0, 6.0],
            "c": ["x", "y", "z"],
        })
        result = get_numeric_columns(df, exclude=[])
        assert set(result) == {"a", "b"}

    def test_get_numeric_columns_all_non_numeric(self):
        """Returns empty list when all columns are non-numeric (excluding target)."""
        df = pd.DataFrame({
            "name": ["Alice", "Bob"],
            "city": ["NYC", "LA"],
            "target": [0, 1],
        })
        result = get_numeric_columns(df, exclude=["target"])
        assert result == []


class TestDetectConstantColumns:
    """Tests for detect_constant_columns."""

    def test_detect_constant_columns(self):
        """Flags columns with zero variance."""
        df = pd.DataFrame({
            "constant": [5, 5, 5, 5],
            "varying": [1, 2, 3, 4],
            "also_constant": [0.0, 0.0, 0.0, 0.0],
        })
        result = detect_constant_columns(df, ["constant", "varying", "also_constant"])
        assert set(result) == {"constant", "also_constant"}

    def test_detect_constant_columns_none_constant(self):
        """Returns empty list when no columns are constant."""
        df = pd.DataFrame({
            "a": [1, 2, 3],
            "b": [4.0, 5.0, 6.0],
        })
        result = detect_constant_columns(df, ["a", "b"])
        assert result == []


class TestValidateDataset:
    """Tests for the full validate_dataset orchestrator."""

    def test_validate_minimum_rows(self):
        """Raises ValueError if fewer than 20 rows."""
        df = pd.DataFrame({
            "feature": range(10),
            "target": [0, 1] * 5,
        })
        with pytest.raises(ValueError, match="20"):
            validate_dataset(df, target_column="target")

    def test_validate_minimum_features(self):
        """Raises ValueError if fewer than 1 numeric feature after exclusions."""
        df = pd.DataFrame({
            "name": ["a"] * 25,
            "target": [0, 1] * 12 + [0],
        })
        with pytest.raises(ValueError, match="numeric feature"):
            validate_dataset(df, target_column="target")

    def test_validate_dataset_target_not_found(self):
        """Raises ValueError if target column doesn't exist."""
        df = pd.DataFrame({
            "feature": range(30),
            "target": [0, 1] * 15,
        })
        with pytest.raises(ValueError, match="not found"):
            validate_dataset(df, target_column="nonexistent")

    def test_validate_dataset_valid(self):
        """Full validation returns correct ValidationResult."""
        rng = np.random.default_rng(42)
        n = 50
        df = pd.DataFrame({
            "feature_a": rng.standard_normal(n),
            "feature_b": rng.standard_normal(n),
            "constant_col": np.ones(n),
            "text_col": ["cat"] * n,
            "target": rng.choice([0, 1], size=n),
        })
        result = validate_dataset(df, target_column="target")

        assert isinstance(result, ValidationResult)
        assert "feature_a" in result.kept_columns
        assert "feature_b" in result.kept_columns
        assert "constant_col" not in result.kept_columns
        assert "text_col" not in result.kept_columns
        assert "constant_col" in result.dropped_columns
        assert "text_col" in result.dropped_columns
        assert len(result.warnings) > 0  # Should warn about constant and non-numeric cols

    def test_validate_dataset_with_sample_data(self):
        """Validates the actual churn_demo.csv sample dataset."""
        sample_path = Path(__file__).resolve().parents[2] / "sample-data" / "churn_demo.csv"
        df = pd.read_csv(sample_path)
        result = validate_dataset(df, target_column="churned")

        assert isinstance(result, ValidationResult)
        expected_features = {
            "tenure_months",
            "monthly_spend",
            "support_tickets",
            "usage_frequency",
            "satisfaction_score",
            "days_since_last_activity",
        }
        assert set(result.kept_columns) == expected_features
        assert result.dropped_columns == []
        assert result.n_rows == 800
