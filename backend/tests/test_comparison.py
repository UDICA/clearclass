"""Tests for the ComparisonRunner (full GP vs HSGP side-by-side).

Fits both models on the same small dataset and verifies that the
comparison metrics are computed correctly. These tests are intentionally
slow (~60-120s) because they fit two MCMC models sequentially.

Uses very small data (N=20, D=2) and minimal MCMC settings (2 chains,
150 warmup, 150 samples) to keep runtime manageable.
"""

import numpy as np
import pytest

from src.models.base import PredictionResult
from src.models.comparison import ComparisonResult, ComparisonRunner
from src.models.gp_classifier import GPClassifier
from src.models.hsgp_classifier import HSGPClassifier


@pytest.fixture(scope="module")
def synthetic_data():
    """Very small synthetic dataset for comparison tests.

    N=20 observations, D=2 features, split 75/25 into train (15) and test (5).
    Kept intentionally small because the comparison runner fits two full
    MCMC models.
    """
    rng = np.random.default_rng(99)
    n = 20
    y = np.concatenate([np.zeros(10, dtype=int), np.ones(10, dtype=int)])

    # Class 0: centered at (0, 0); Class 1: centered at (1.5, 1.5)
    X = np.zeros((n, 2))
    X[y == 0] = rng.normal(loc=0.0, scale=1.0, size=(10, 2))
    X[y == 1] = rng.normal(loc=1.5, scale=1.0, size=(10, 2))

    # Shuffle
    idx = rng.permutation(n)
    X, y = X[idx], y[idx]

    # Split 75/25
    n_train = 15
    return {
        "X_train": X[:n_train],
        "y_train": y[:n_train],
        "X_test": X[n_train:],
        "y_test": y[n_train:],
        "n_train": n_train,
        "n_test": n - n_train,
    }


@pytest.fixture(scope="module")
def comparison_result(synthetic_data):
    """Run the comparison once and share across all tests in this module."""
    gp = GPClassifier(chains=2, warmup=150, samples=150)
    hsgp = HSGPClassifier(chains=2, warmup=150, samples=150, m_basis=15)

    runner = ComparisonRunner(gp_classifier=gp, hsgp_classifier=hsgp)
    result = runner.compare(
        X_train=synthetic_data["X_train"],
        y_train=synthetic_data["y_train"],
        X_test=synthetic_data["X_test"],
    )
    return result


class TestComparisonRunner:
    """Tests for ComparisonRunner.compare()."""

    def test_comparison_runs_both_models(self, comparison_result):
        """Both GP and HSGP predictions are present in the result."""
        assert isinstance(comparison_result, ComparisonResult)

        # Train predictions from both models
        assert isinstance(comparison_result.gp_predictions, PredictionResult)
        assert isinstance(comparison_result.hsgp_predictions, PredictionResult)

        # Test predictions from both models
        assert isinstance(comparison_result.gp_predictions_test, PredictionResult)
        assert isinstance(comparison_result.hsgp_predictions_test, PredictionResult)

    def test_comparison_metrics_computed(self, comparison_result):
        """RMSE, CI overlap, and mean absolute difference are present and reasonable."""
        # RMSE between posterior means should be non-negative
        assert comparison_result.rmse_posterior_means >= 0.0

        # Mean CI overlap should be between 0 and 1
        assert 0.0 <= comparison_result.mean_ci_overlap <= 1.0

        # Mean absolute difference should be non-negative and bounded
        assert comparison_result.mean_absolute_diff >= 0.0
        assert comparison_result.mean_absolute_diff <= 1.0

    def test_comparison_per_observation(self, comparison_result, synthetic_data):
        """Per-observation data has correct length and expected keys."""
        per_obs = comparison_result.per_observation

        # One entry per training observation
        assert len(per_obs) == synthetic_data["n_train"]

        # Each entry should have comparison data
        for entry in per_obs:
            assert "observation_index" in entry
            assert "gp_posterior_mean" in entry
            assert "hsgp_posterior_mean" in entry
            assert "absolute_diff" in entry
            assert "ci_95_overlap" in entry

            # Posterior means should be valid probabilities
            assert 0.0 <= entry["gp_posterior_mean"] <= 1.0
            assert 0.0 <= entry["hsgp_posterior_mean"] <= 1.0

            # Absolute difference should be non-negative
            assert entry["absolute_diff"] >= 0.0

            # CI overlap should be in [0, 1]
            assert 0.0 <= entry["ci_95_overlap"] <= 1.0
