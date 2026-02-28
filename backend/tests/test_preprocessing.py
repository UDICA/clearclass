"""Tests for the data preprocessing module."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.data.preprocessing import (
    PreprocessedData,
    TrainTestSplit,
    preprocess,
    split_data,
    standardize_features,
)

SAMPLE_DATA_PATH = Path(
    "/mnt/d/Proyectos-IA/github_public_repos/clearclass/sample-data/churn_demo.csv"
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a sample DataFrame for testing."""
    rng = np.random.default_rng(42)
    n = 100
    return pd.DataFrame({
        "feature_a": rng.standard_normal(n) * 10 + 50,
        "feature_b": rng.standard_normal(n) * 5 + 100,
        "feature_c": rng.uniform(0, 1, n),
        "target": rng.choice([0, 1], size=n),
    })


@pytest.fixture
def feature_columns() -> list[str]:
    """Feature column names matching the sample DataFrame."""
    return ["feature_a", "feature_b", "feature_c"]


class TestStandardizeFeatures:
    """Tests for standardize_features."""

    def test_standardize_features(self, sample_df: pd.DataFrame, feature_columns: list[str]):
        """Output has approximately mean=0 and std=1 for each feature."""
        X = sample_df[feature_columns]
        X_scaled, scaler = standardize_features(X)

        # Mean should be approximately 0
        np.testing.assert_allclose(X_scaled.mean(axis=0), 0.0, atol=1e-10)
        # Std should be approximately 1
        np.testing.assert_allclose(X_scaled.std(axis=0, ddof=0), 1.0, atol=1e-10)

    def test_standardize_preserves_shape(
        self, sample_df: pd.DataFrame, feature_columns: list[str]
    ):
        """Standardized output has same shape as input."""
        X = sample_df[feature_columns]
        X_scaled, scaler = standardize_features(X)
        assert X_scaled.shape == X.shape

    def test_standardize_returns_scaler(
        self, sample_df: pd.DataFrame, feature_columns: list[str]
    ):
        """Returns a fitted StandardScaler that can transform new data."""
        X = sample_df[feature_columns]
        X_scaled, scaler = standardize_features(X)

        assert isinstance(scaler, StandardScaler)

        # Scaler can transform new data consistently
        X_new = sample_df[feature_columns].iloc[:5]
        X_new_scaled, _ = standardize_features(X_new, scaler=scaler)
        assert X_new_scaled.shape == (5, 3)

    def test_standardize_with_existing_scaler(
        self, sample_df: pd.DataFrame, feature_columns: list[str]
    ):
        """When given an existing scaler, uses it instead of fitting a new one."""
        X = sample_df[feature_columns]
        _, scaler = standardize_features(X)

        # Use the scaler on a subset -- should NOT re-fit
        X_subset = sample_df[feature_columns].iloc[:10]
        X_subset_scaled, returned_scaler = standardize_features(X_subset, scaler=scaler)

        # The returned scaler should be the same object
        assert returned_scaler is scaler

        # Values should differ from fitting on the subset alone
        X_subset_refit, _ = standardize_features(X_subset)
        assert not np.allclose(X_subset_scaled, X_subset_refit)

    def test_standardize_returns_ndarray(
        self, sample_df: pd.DataFrame, feature_columns: list[str]
    ):
        """Output is a numpy ndarray."""
        X = sample_df[feature_columns]
        X_scaled, _ = standardize_features(X)
        assert isinstance(X_scaled, np.ndarray)


class TestSplitData:
    """Tests for split_data."""

    def test_train_test_split_ratio(self, sample_df: pd.DataFrame, feature_columns: list[str]):
        """Respects the configured train/test ratio."""
        X = sample_df[feature_columns].values
        y = sample_df["target"].values
        n = len(y)

        split = split_data(X, y, train_ratio=0.8, random_state=42)

        expected_train = int(n * 0.8)
        # Allow +-1 due to stratification rounding
        assert abs(len(split.y_train) - expected_train) <= 1
        assert abs(len(split.y_test) - (n - expected_train)) <= 1
        # Total should equal original
        assert len(split.y_train) + len(split.y_test) == n

    def test_train_test_split_stratified(
        self, sample_df: pd.DataFrame, feature_columns: list[str]
    ):
        """Class proportions are similar in train and test sets."""
        X = sample_df[feature_columns].values
        y = sample_df["target"].values

        split = split_data(X, y, train_ratio=0.8, random_state=42)

        original_ratio = y.mean()
        train_ratio = split.y_train.mean()
        test_ratio = split.y_test.mean()

        # Proportions should be close (within 5 percentage points)
        assert abs(train_ratio - original_ratio) < 0.05
        assert abs(test_ratio - original_ratio) < 0.05

    def test_split_returns_pydantic_model(
        self, sample_df: pd.DataFrame, feature_columns: list[str]
    ):
        """split_data returns a TrainTestSplit instance."""
        X = sample_df[feature_columns].values
        y = sample_df["target"].values

        split = split_data(X, y, train_ratio=0.8, random_state=42)
        assert isinstance(split, TrainTestSplit)

    def test_split_shapes_consistent(
        self, sample_df: pd.DataFrame, feature_columns: list[str]
    ):
        """X and y shapes are consistent within train and test sets."""
        X = sample_df[feature_columns].values
        y = sample_df["target"].values

        split = split_data(X, y, train_ratio=0.8, random_state=42)

        assert split.X_train.shape[0] == len(split.y_train)
        assert split.X_test.shape[0] == len(split.y_test)
        assert split.X_train.shape[1] == X.shape[1]
        assert split.X_test.shape[1] == X.shape[1]

    def test_split_indices_present(
        self, sample_df: pd.DataFrame, feature_columns: list[str]
    ):
        """Split result includes train and test indices."""
        X = sample_df[feature_columns].values
        y = sample_df["target"].values

        split = split_data(X, y, train_ratio=0.8, random_state=42)

        assert len(split.train_indices) == len(split.y_train)
        assert len(split.test_indices) == len(split.y_test)
        # Indices should partition the original dataset
        all_indices = set(split.train_indices.tolist()) | set(split.test_indices.tolist())
        assert all_indices == set(range(len(y)))

    def test_split_deterministic(self, sample_df: pd.DataFrame, feature_columns: list[str]):
        """Same random_state produces same split."""
        X = sample_df[feature_columns].values
        y = sample_df["target"].values

        split1 = split_data(X, y, train_ratio=0.8, random_state=42)
        split2 = split_data(X, y, train_ratio=0.8, random_state=42)

        np.testing.assert_array_equal(split1.train_indices, split2.train_indices)
        np.testing.assert_array_equal(split1.test_indices, split2.test_indices)


class TestPreprocess:
    """Tests for the full preprocess pipeline."""

    def test_preprocess_pipeline(self, sample_df: pd.DataFrame, feature_columns: list[str]):
        """End-to-end: raw DataFrame to standardized train/test splits."""
        result = preprocess(
            df=sample_df,
            target_column="target",
            feature_columns=feature_columns,
            train_ratio=0.8,
            random_state=42,
        )

        assert isinstance(result, PreprocessedData)

        # Train features should be standardized (mean~0, std~1)
        train_mean = result.split.X_train.mean(axis=0)
        train_std = result.split.X_train.std(axis=0, ddof=0)
        np.testing.assert_allclose(train_mean, 0.0, atol=1e-10)
        np.testing.assert_allclose(train_std, 1.0, atol=1e-10)

        # Test features should be transformed with train scaler (not re-fit)
        # So mean/std won't be exactly 0/1, but should be reasonable
        test_mean = result.split.X_test.mean(axis=0)
        assert all(abs(m) < 2.0 for m in test_mean)  # Not wildly off

        # Scaler should be present
        assert isinstance(result.scaler, StandardScaler)

        # Feature columns should be recorded
        assert result.feature_columns == feature_columns

    def test_preprocess_sample_data(self):
        """Full preprocessing of the sample churn dataset."""
        df = pd.read_csv(SAMPLE_DATA_PATH)
        feature_columns = [
            "tenure_months",
            "monthly_spend",
            "support_tickets",
            "usage_frequency",
            "satisfaction_score",
            "days_since_last_activity",
        ]

        result = preprocess(
            df=df,
            target_column="churned",
            feature_columns=feature_columns,
            train_ratio=0.8,
            random_state=42,
        )

        assert isinstance(result, PreprocessedData)
        assert result.split.X_train.shape[1] == 6
        assert result.split.X_train.shape[0] + result.split.X_test.shape[0] == 800
        assert result.feature_columns == feature_columns

        # Verify stratification on the churn dataset
        original_churn_rate = df["churned"].mean()
        train_churn_rate = result.split.y_train.mean()
        assert abs(train_churn_rate - original_churn_rate) < 0.03
