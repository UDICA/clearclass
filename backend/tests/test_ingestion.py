"""Tests for the data ingestion module."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.ingestion import (
    ColumnAnalysis,
    IngestedData,
    analyze_columns,
    ingest_dataset,
    load_csv,
)

SAMPLE_DATA_PATH = Path(
    "/mnt/d/Proyectos-IA/github_public_repos/clearclass/sample-data/churn_demo.csv"
)


@pytest.fixture
def valid_csv(tmp_path: Path) -> Path:
    """Create a valid CSV file for testing."""
    df = pd.DataFrame({
        "feature_a": np.random.default_rng(42).standard_normal(50),
        "feature_b": np.random.default_rng(43).standard_normal(50),
        "text_col": ["cat"] * 25 + ["dog"] * 25,
        "target": np.random.default_rng(44).choice([0, 1], size=50),
    })
    path = tmp_path / "valid.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def empty_csv(tmp_path: Path) -> Path:
    """Create an empty CSV file (headers only)."""
    path = tmp_path / "empty.csv"
    path.write_text("col_a,col_b,target\n")
    return path


@pytest.fixture
def no_numeric_csv(tmp_path: Path) -> Path:
    """Create a CSV with no numeric columns except target."""
    df = pd.DataFrame({
        "name": [f"person_{i}" for i in range(30)],
        "city": ["NYC", "LA", "CHI"] * 10,
        "target": [0, 1] * 15,
    })
    path = tmp_path / "no_numeric.csv"
    df.to_csv(path, index=False)
    return path


class TestLoadCsv:
    """Tests for load_csv."""

    def test_load_csv_valid(self, valid_csv: Path):
        """Loads a valid CSV file and returns a DataFrame."""
        df = load_csv(valid_csv)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 50
        assert "feature_a" in df.columns

    def test_load_csv_missing_file(self, tmp_path: Path):
        """Raises FileNotFoundError for a nonexistent file."""
        with pytest.raises(FileNotFoundError):
            load_csv(tmp_path / "nonexistent.csv")

    def test_load_csv_empty(self, empty_csv: Path):
        """Raises ValueError for a CSV with no data rows."""
        with pytest.raises(ValueError, match="empty"):
            load_csv(empty_csv)

    def test_load_csv_sample_data(self):
        """Loads the actual sample churn dataset."""
        df = load_csv(SAMPLE_DATA_PATH)
        assert len(df) == 800
        assert "churned" in df.columns


class TestAnalyzeColumns:
    """Tests for analyze_columns."""

    def test_detect_target_column(self, valid_csv: Path):
        """Correctly identifies and validates the target column."""
        df = load_csv(valid_csv)
        analysis = analyze_columns(df, target_column="target")
        assert isinstance(analysis, ColumnAnalysis)
        assert analysis.target_column == "target"

    def test_column_analysis(self, valid_csv: Path):
        """Returns correct kept/dropped column report."""
        df = load_csv(valid_csv)
        analysis = analyze_columns(df, target_column="target")

        # Numeric features should be kept
        assert "feature_a" in analysis.kept_columns
        assert "feature_b" in analysis.kept_columns

        # Non-numeric should be dropped
        assert "text_col" in analysis.dropped_columns
        assert "text_col" in analysis.drop_reasons

    def test_column_analysis_target_not_in_kept(self, valid_csv: Path):
        """Target column should not appear in kept feature columns."""
        df = load_csv(valid_csv)
        analysis = analyze_columns(df, target_column="target")
        assert "target" not in analysis.kept_columns
        assert "target" not in analysis.dropped_columns

    def test_load_csv_no_numeric_columns(self, no_numeric_csv: Path):
        """Raises ValueError when no numeric features exist."""
        df = load_csv(no_numeric_csv)
        with pytest.raises(ValueError, match="numeric feature"):
            analyze_columns(df, target_column="target")

    def test_column_analysis_sample_data(self):
        """Analyzes the actual sample churn dataset correctly."""
        df = load_csv(SAMPLE_DATA_PATH)
        analysis = analyze_columns(df, target_column="churned")

        expected_features = {
            "tenure_months",
            "monthly_spend",
            "support_tickets",
            "usage_frequency",
            "satisfaction_score",
            "days_since_last_activity",
        }
        assert set(analysis.kept_columns) == expected_features
        assert analysis.dropped_columns == []


class TestIngestDataset:
    """Tests for the full ingest_dataset orchestrator."""

    def test_ingest_dataset_valid(self, valid_csv: Path):
        """Full ingestion returns IngestedData with correct structure."""
        result = ingest_dataset(valid_csv, target_column="target")

        assert isinstance(result, IngestedData)
        assert isinstance(result.df, pd.DataFrame)
        assert len(result.df) == 50
        assert result.target_column == "target"
        assert "feature_a" in result.feature_columns
        assert "feature_b" in result.feature_columns
        assert "text_col" not in result.feature_columns

    def test_ingest_dataset_missing_file(self, tmp_path: Path):
        """Raises FileNotFoundError for nonexistent file."""
        with pytest.raises(FileNotFoundError):
            ingest_dataset(tmp_path / "nope.csv", target_column="target")

    def test_ingest_dataset_sample_data(self):
        """Full ingestion of the sample churn dataset."""
        result = ingest_dataset(SAMPLE_DATA_PATH, target_column="churned")

        assert result.n_rows == 800
        assert result.n_features == 6
        assert result.target_column == "churned"
        assert len(result.feature_columns) == 6
        assert result.column_analysis.dropped_columns == []
