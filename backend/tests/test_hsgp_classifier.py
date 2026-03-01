"""Tests for the HSGP (Hilbert Space approximate) GP binary classifier.

Uses a small synthetic dataset (N=30, D=2) and minimal MCMC settings
(2 chains, 200 warmup, 200 samples) to keep test execution reasonable
while still verifying the full fit-predict-diagnose pipeline.

The model is fitted once via a module-scoped fixture and reused across
all test methods to avoid redundant STAN compilation and sampling.
"""

import numpy as np
import pytest

from src.models.base import BaseClassifier, FitResult, PredictionResult
from src.models.hsgp_classifier import HSGPClassifier


@pytest.fixture(scope="module")
def synthetic_data():
    """Small synthetic binary classification dataset.

    N=30 observations, D=2 features, split 80/20 into train (24) and test (6).
    Features are drawn from class-conditional normals so the HSGP has something
    to learn, but the dataset is intentionally tiny for speed.
    """
    rng = np.random.default_rng(42)
    n = 30
    y = np.concatenate([np.zeros(15, dtype=int), np.ones(15, dtype=int)])

    # Class 0: centered at (0, 0); Class 1: centered at (1.5, 1.5)
    X = np.zeros((n, 2))
    X[y == 0] = rng.normal(loc=0.0, scale=1.0, size=(15, 2))
    X[y == 1] = rng.normal(loc=1.5, scale=1.0, size=(15, 2))

    # Shuffle
    idx = rng.permutation(n)
    X, y = X[idx], y[idx]

    # Split 80/20
    n_train = 24
    return {
        "X_train": X[:n_train],
        "y_train": y[:n_train],
        "X_test": X[n_train:],
        "y_test": y[n_train:],
        "n_train": n_train,
        "n_test": n - n_train,
        "n_features": 2,
    }


@pytest.fixture(scope="module")
def fitted_model(synthetic_data):
    """Fit the HSGP classifier once and share across all tests in this module.

    Uses minimal MCMC settings: 2 chains, 200 warmup, 200 samples.
    This is enough to verify the interface works; diagnostic quality
    is not the concern here.
    """
    clf = HSGPClassifier(chains=2, warmup=200, samples=200)
    fit_result = clf.fit(
        X_train=synthetic_data["X_train"],
        y_train=synthetic_data["y_train"],
        X_test=synthetic_data["X_test"],
    )
    return clf, fit_result


class TestHSGPFit:
    """Tests for HSGPClassifier.fit()."""

    def test_hsgp_fit_returns_fit_result(self, fitted_model):
        """fit() returns a FitResult with valid fields."""
        _, fit_result = fitted_model

        assert isinstance(fit_result, FitResult)
        assert fit_result.fit_time_seconds > 0
        assert fit_result.n_divergences >= 0
        assert fit_result.n_chains == 2
        assert fit_result.n_samples_per_chain == 200
        assert fit_result.inference_data is not None

    def test_hsgp_is_base_classifier(self, fitted_model):
        """HSGPClassifier is a subclass of BaseClassifier."""
        clf, _ = fitted_model
        assert isinstance(clf, BaseClassifier)


class TestHSGPPredict:
    """Tests for HSGPClassifier prediction methods."""

    def test_hsgp_predict_train_shape(self, fitted_model, synthetic_data):
        """predict_train() returns posterior_mean of length N_train."""
        clf, _ = fitted_model
        result = clf.predict_train()

        assert isinstance(result, PredictionResult)
        assert len(result.posterior_mean) == synthetic_data["n_train"]
        assert len(result.posterior_median) == synthetic_data["n_train"]
        assert len(result.ci_95_lower) == synthetic_data["n_train"]
        assert len(result.ci_95_upper) == synthetic_data["n_train"]
        assert len(result.high_uncertainty_flags) == synthetic_data["n_train"]
        assert len(result.boundary_straddle_flags) == synthetic_data["n_train"]

    def test_hsgp_predict_test_shape(self, fitted_model, synthetic_data):
        """predict_test() returns posterior_mean of length N_test."""
        clf, _ = fitted_model
        result = clf.predict_test()

        assert isinstance(result, PredictionResult)
        assert len(result.posterior_mean) == synthetic_data["n_test"]
        assert len(result.posterior_median) == synthetic_data["n_test"]
        assert len(result.ci_95_lower) == synthetic_data["n_test"]
        assert len(result.ci_95_upper) == synthetic_data["n_test"]
        assert len(result.high_uncertainty_flags) == synthetic_data["n_test"]
        assert len(result.boundary_straddle_flags) == synthetic_data["n_test"]

    def test_hsgp_predictions_in_range(self, fitted_model):
        """All posterior means are in [0, 1] — they're probabilities."""
        clf, _ = fitted_model

        train_result = clf.predict_train()
        test_result = clf.predict_test()

        for result in [train_result, test_result]:
            means = np.array(result.posterior_mean)
            assert np.all(means >= 0.0), f"Found negative posterior mean: {means.min()}"
            assert np.all(means <= 1.0), f"Found posterior mean > 1: {means.max()}"

            medians = np.array(result.posterior_median)
            assert np.all(medians >= 0.0)
            assert np.all(medians <= 1.0)

            # CI bounds should also be in [0, 1]
            for field in ["ci_50_lower", "ci_50_upper", "ci_80_lower", "ci_80_upper",
                          "ci_95_lower", "ci_95_upper"]:
                vals = np.array(getattr(result, field))
                assert np.all(vals >= 0.0), f"{field} has value below 0"
                assert np.all(vals <= 1.0), f"{field} has value above 1"

    def test_hsgp_credible_intervals_ordered(self, fitted_model):
        """95% CI is wider than 80% CI, which is wider than 50% CI."""
        clf, _ = fitted_model

        for result in [clf.predict_train(), clf.predict_test()]:
            ci_50_width = np.array(result.ci_50_upper) - np.array(result.ci_50_lower)
            ci_80_width = np.array(result.ci_80_upper) - np.array(result.ci_80_lower)
            ci_95_width = np.array(result.ci_95_upper) - np.array(result.ci_95_lower)

            # Wider intervals should be >= narrower ones (with tiny tolerance for
            # floating-point edge cases)
            assert np.all(ci_80_width >= ci_50_width - 1e-10), (
                "80% CI is narrower than 50% CI for some observations"
            )
            assert np.all(ci_95_width >= ci_80_width - 1e-10), (
                "95% CI is narrower than 80% CI for some observations"
            )

    def test_hsgp_posterior_samples_shape(self, fitted_model, synthetic_data):
        """posterior_samples has shape (n_draws, n_obs)."""
        clf, _ = fitted_model

        train_result = clf.predict_train()
        test_result = clf.predict_test()

        train_samples = np.asarray(train_result.posterior_samples)
        test_samples = np.asarray(test_result.posterior_samples)

        # n_draws = n_chains * n_samples_per_chain = 2 * 200 = 400
        expected_draws = 2 * 200

        assert train_samples.shape == (expected_draws, synthetic_data["n_train"])
        assert test_samples.shape == (expected_draws, synthetic_data["n_test"])


class TestHSGPFeatureRelevance:
    """Tests for ARD length-scale extraction."""

    def test_hsgp_feature_relevance_keys(self, fitted_model, synthetic_data):
        """Returns one length-scale entry per feature."""
        clf, _ = fitted_model
        relevance = clf.get_feature_relevance()

        assert "length_scales" in relevance
        ls = relevance["length_scales"]

        assert len(ls) == synthetic_data["n_features"]

        # Each feature entry should have summary statistics
        for _i, entry in enumerate(ls):
            assert "feature_index" in entry
            assert "mean" in entry
            assert "median" in entry
            assert "ci_95_lower" in entry
            assert "ci_95_upper" in entry
            assert "samples" in entry
            assert entry["mean"] > 0, "Length-scale must be positive"
            assert entry["median"] > 0, "Length-scale must be positive"


class TestHSGPDiagnostics:
    """Tests for MCMC diagnostics extraction."""

    def test_hsgp_diagnostics_keys(self, fitted_model):
        """Returns diagnostics dict with rhat, ess, and divergence info."""
        clf, _ = fitted_model
        diags = clf.get_diagnostics()

        assert "rhat" in diags
        assert "ess_bulk" in diags
        assert "ess_tail" in diags
        assert "n_divergences" in diags
        assert "n_max_treedepth" in diags

        # Rhat should be a dict of parameter -> value
        assert isinstance(diags["rhat"], dict)
        assert len(diags["rhat"]) > 0

        # ESS should be positive where present
        for key in ["ess_bulk", "ess_tail"]:
            assert isinstance(diags[key], dict)
            for param, val in diags[key].items():
                assert val > 0, f"{key} for {param} is not positive"

        # Divergences count should be non-negative
        assert diags["n_divergences"] >= 0


class TestHSGPBasisFunctions:
    """Tests for configurable basis functions."""

    def test_hsgp_basis_functions_configurable(self, synthetic_data):
        """Fit with different M values; both should produce results."""
        results = {}
        for m in [10, 25]:
            clf = HSGPClassifier(
                m_basis=m,
                chains=2,
                warmup=200,
                samples=200,
            )
            fit_result = clf.fit(
                X_train=synthetic_data["X_train"],
                y_train=synthetic_data["y_train"],
                X_test=synthetic_data["X_test"],
            )
            results[m] = fit_result

        # Both should produce valid FitResults
        for m, fit_result in results.items():
            assert isinstance(fit_result, FitResult), f"M={m} did not produce FitResult"
            assert fit_result.fit_time_seconds > 0


class TestHSGPPreFitGuards:
    """Calling methods before fit() should raise RuntimeError."""

    def test_predict_train_before_fit(self):
        clf = HSGPClassifier()
        with pytest.raises(RuntimeError, match="not been fitted"):
            clf.predict_train()

    def test_predict_test_before_fit(self):
        clf = HSGPClassifier()
        with pytest.raises(RuntimeError, match="not been fitted"):
            clf.predict_test()

    def test_feature_relevance_before_fit(self):
        clf = HSGPClassifier()
        with pytest.raises(RuntimeError, match="not been fitted"):
            clf.get_feature_relevance()

    def test_diagnostics_before_fit(self):
        clf = HSGPClassifier()
        with pytest.raises(RuntimeError, match="not been fitted"):
            clf.get_diagnostics()
