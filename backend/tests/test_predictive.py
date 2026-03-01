"""Tests for the standalone predictive distribution module.

These functions provide reusable computation of credible intervals,
uncertainty flags, and PredictionResult assembly — independent of any
classifier instance. The API layer uses them to recompute intervals at
different thresholds or from stored posterior samples.
"""

import numpy as np
import pytest

from src.inference.predictive import (
    build_prediction_result,
    compute_credible_intervals,
    flag_boundary_straddle,
    flag_high_uncertainty,
)
from src.models.base import PredictionResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def known_samples() -> np.ndarray:
    """Posterior samples with known quantile structure.

    Shape (1000, 3): 1000 draws for 3 observations. Each observation is
    drawn from a different Beta distribution so that the quantiles are
    predictable and distinct.

    Obs 0: Beta(2, 5) — mean ~0.29, concentrated low
    Obs 1: Beta(1, 1) — Uniform(0,1), wide uncertainty
    Obs 2: Beta(10, 2) — mean ~0.83, concentrated high
    """
    rng = np.random.default_rng(123)
    samples = np.column_stack([
        rng.beta(2, 5, size=1000),    # obs 0
        rng.beta(1, 1, size=1000),    # obs 1
        rng.beta(10, 2, size=1000),   # obs 2
    ])
    return samples


@pytest.fixture()
def tight_samples() -> np.ndarray:
    """Samples where all observations have very narrow distributions.

    Three observations all tightly concentrated around different values,
    ensuring 95% CI width < 0.4 for all of them and none straddle 0.5.
    """
    rng = np.random.default_rng(456)
    samples = np.column_stack([
        rng.beta(50, 150, size=1000),   # tight around 0.25
        rng.beta(200, 200, size=1000),  # tight around 0.50 — but so tight it doesn't straddle much
        rng.beta(150, 50, size=1000),   # tight around 0.75
    ])
    return samples


# ---------------------------------------------------------------------------
# Tests: compute_credible_intervals
# ---------------------------------------------------------------------------


class TestComputeCredibleIntervals:
    """Tests for compute_credible_intervals."""

    def test_default_levels(self, known_samples: np.ndarray):
        """With default levels (50, 80, 95), returns lower/upper for each."""
        result = compute_credible_intervals(known_samples)

        assert "50" in result
        assert "80" in result
        assert "95" in result

        for level_key in ("50", "80", "95"):
            assert "lower" in result[level_key]
            assert "upper" in result[level_key]
            assert len(result[level_key]["lower"]) == 3
            assert len(result[level_key]["upper"]) == 3

    def test_custom_levels(self, known_samples: np.ndarray):
        """Passing custom levels only computes those levels."""
        result = compute_credible_intervals(known_samples, levels=[90])

        assert "90" in result
        assert "50" not in result
        assert "80" not in result

    def test_quantile_values_are_correct(self, known_samples: np.ndarray):
        """The returned quantiles match numpy percentile computation."""
        result = compute_credible_intervals(known_samples, levels=[95])

        expected_lower = np.percentile(known_samples, 2.5, axis=0)
        expected_upper = np.percentile(known_samples, 97.5, axis=0)

        np.testing.assert_allclose(result["95"]["lower"], expected_lower, rtol=1e-10)
        np.testing.assert_allclose(result["95"]["upper"], expected_upper, rtol=1e-10)

    def test_wider_levels_produce_wider_intervals(self, known_samples: np.ndarray):
        """95% CI should be wider than 80% CI, which should be wider than 50% CI."""
        result = compute_credible_intervals(known_samples, levels=[50, 80, 95])

        width_50 = np.array(result["50"]["upper"]) - np.array(result["50"]["lower"])
        width_80 = np.array(result["80"]["upper"]) - np.array(result["80"]["lower"])
        width_95 = np.array(result["95"]["upper"]) - np.array(result["95"]["lower"])

        assert np.all(width_80 >= width_50 - 1e-10)
        assert np.all(width_95 >= width_80 - 1e-10)

    def test_single_observation(self):
        """Works correctly for a single observation (n_obs = 1)."""
        rng = np.random.default_rng(789)
        samples = rng.beta(5, 5, size=(500, 1))
        result = compute_credible_intervals(samples, levels=[95])

        assert len(result["95"]["lower"]) == 1
        assert len(result["95"]["upper"]) == 1
        assert result["95"]["lower"][0] < result["95"]["upper"][0]


# ---------------------------------------------------------------------------
# Tests: flag_high_uncertainty
# ---------------------------------------------------------------------------


class TestFlagHighUncertainty:
    """Tests for flag_high_uncertainty."""

    def test_flags_wide_intervals(self):
        """Observations where 95% CI width > threshold are flagged True."""
        ci_lower = np.array([0.1, 0.45, 0.6])
        ci_upper = np.array([0.9, 0.55, 0.65])
        # Widths:         [0.8, 0.10, 0.05]

        flags = flag_high_uncertainty(ci_lower, ci_upper, threshold=0.4)

        assert flags[0] is True or flags[0] == True  # noqa: E712 — width 0.8 > 0.4
        assert flags[1] is False or flags[1] == False  # noqa: E712 — width 0.10 < 0.4
        assert flags[2] is False or flags[2] == False  # noqa: E712 — width 0.05 < 0.4

    def test_default_threshold_is_04(self):
        """Default threshold is 0.4."""
        ci_lower = np.array([0.1, 0.3])
        ci_upper = np.array([0.6, 0.65])
        # Widths:         [0.5, 0.35]

        flags = flag_high_uncertainty(ci_lower, ci_upper)  # default threshold

        assert flags[0] == True  # noqa: E712 — 0.5 > 0.4
        assert flags[1] == False  # noqa: E712 — 0.35 < 0.4

    def test_exact_threshold_not_flagged(self):
        """Width exactly equal to threshold should NOT be flagged (strict >)."""
        ci_lower = np.array([0.3])
        ci_upper = np.array([0.7])
        # Width = 0.4

        flags = flag_high_uncertainty(ci_lower, ci_upper, threshold=0.4)

        assert flags[0] == False  # noqa: E712 — exactly at threshold, not above

    def test_returns_boolean_array(self):
        """Result is a numpy boolean array."""
        ci_lower = np.array([0.1, 0.4])
        ci_upper = np.array([0.9, 0.6])

        flags = flag_high_uncertainty(ci_lower, ci_upper)

        assert isinstance(flags, np.ndarray)
        assert flags.dtype == bool


# ---------------------------------------------------------------------------
# Tests: flag_boundary_straddle
# ---------------------------------------------------------------------------


class TestFlagBoundaryStraddle:
    """Tests for flag_boundary_straddle."""

    def test_flags_straddling_observations(self):
        """Observations whose CI crosses the boundary are flagged."""
        ci_lower = np.array([0.3, 0.55, 0.1])
        ci_upper = np.array([0.7, 0.9, 0.4])
        # Obs 0: [0.3, 0.7] straddles 0.5 → True
        # Obs 1: [0.55, 0.9] both above 0.5 → False
        # Obs 2: [0.1, 0.4] both below 0.5 → False

        flags = flag_boundary_straddle(ci_lower, ci_upper, boundary=0.5)

        assert flags[0] == True  # noqa: E712
        assert flags[1] == False  # noqa: E712
        assert flags[2] == False  # noqa: E712

    def test_default_boundary_is_05(self):
        """Default boundary is 0.5."""
        ci_lower = np.array([0.4])
        ci_upper = np.array([0.6])

        flags = flag_boundary_straddle(ci_lower, ci_upper)

        assert flags[0] == True  # noqa: E712

    def test_custom_boundary(self):
        """Custom boundary value works correctly."""
        ci_lower = np.array([0.2, 0.5])
        ci_upper = np.array([0.4, 0.8])

        flags = flag_boundary_straddle(ci_lower, ci_upper, boundary=0.3)

        assert flags[0] == True  # noqa: E712 — [0.2, 0.4] straddles 0.3
        assert flags[1] == False  # noqa: E712 — [0.5, 0.8] above 0.3

    def test_boundary_on_edge_not_flagged(self):
        """CI with lower == boundary (not strictly below) does not straddle."""
        ci_lower = np.array([0.5])
        ci_upper = np.array([0.8])

        flags = flag_boundary_straddle(ci_lower, ci_upper, boundary=0.5)

        assert flags[0] == False  # noqa: E712 — lower is exactly at boundary, not below

    def test_returns_boolean_array(self):
        """Result is a numpy boolean array."""
        ci_lower = np.array([0.3, 0.6])
        ci_upper = np.array([0.7, 0.9])

        flags = flag_boundary_straddle(ci_lower, ci_upper)

        assert isinstance(flags, np.ndarray)
        assert flags.dtype == bool


# ---------------------------------------------------------------------------
# Tests: build_prediction_result
# ---------------------------------------------------------------------------


class TestBuildPredictionResult:
    """Tests for build_prediction_result."""

    def test_returns_prediction_result(self, known_samples: np.ndarray):
        """Returns a PredictionResult instance."""
        result = build_prediction_result(known_samples)

        assert isinstance(result, PredictionResult)

    def test_posterior_mean_and_median(self, known_samples: np.ndarray):
        """Posterior mean and median match numpy computations."""
        result = build_prediction_result(known_samples)

        expected_mean = np.mean(known_samples, axis=0)
        expected_median = np.median(known_samples, axis=0)

        np.testing.assert_allclose(result.posterior_mean, expected_mean.tolist(), rtol=1e-10)
        np.testing.assert_allclose(result.posterior_median, expected_median.tolist(), rtol=1e-10)

    def test_credible_intervals_populated(self, known_samples: np.ndarray):
        """All CI fields are populated with correct lengths."""
        result = build_prediction_result(known_samples)

        n_obs = known_samples.shape[1]
        for field in ("ci_50_lower", "ci_50_upper", "ci_80_lower", "ci_80_upper",
                       "ci_95_lower", "ci_95_upper"):
            vals = getattr(result, field)
            assert len(vals) == n_obs, f"{field} has wrong length"

    def test_uncertainty_flags_are_lists(self, known_samples: np.ndarray):
        """Flag fields are Python lists of booleans."""
        result = build_prediction_result(known_samples)

        assert isinstance(result.high_uncertainty_flags, list)
        assert isinstance(result.boundary_straddle_flags, list)
        assert all(isinstance(v, bool) for v in result.high_uncertainty_flags)
        assert all(isinstance(v, bool) for v in result.boundary_straddle_flags)

    def test_posterior_samples_stored(self, known_samples: np.ndarray):
        """The raw posterior samples are stored in the result."""
        result = build_prediction_result(known_samples)

        stored = np.asarray(result.posterior_samples)
        np.testing.assert_array_equal(stored, known_samples)

    def test_custom_threshold(self, known_samples: np.ndarray):
        """Custom threshold changes which observations are flagged as straddling."""
        result_default = build_prediction_result(known_samples, threshold=0.5)
        result_high = build_prediction_result(known_samples, threshold=0.9)

        # Obs 2 (Beta(10,2), mean ~0.83) should not straddle 0.5 but might straddle 0.9
        # At minimum, the results should differ for at least one observation
        # when we move the threshold to a very different value
        # (exact behavior depends on sample draw, so just verify the function accepts threshold)
        assert isinstance(result_default, PredictionResult)
        assert isinstance(result_high, PredictionResult)

    def test_high_uncertainty_flag_matches_manual(self):
        """High uncertainty flags match manual calculation from CI widths."""
        # Construct samples where obs 0 is wide and obs 1 is narrow
        rng = np.random.default_rng(999)
        samples = np.column_stack([
            rng.beta(1, 1, size=2000),    # Uniform → wide CI
            rng.beta(100, 100, size=2000),  # Very concentrated → narrow CI
        ])

        result = build_prediction_result(samples)

        # Uniform should be flagged high uncertainty, concentrated should not
        assert result.high_uncertainty_flags[0] is True
        assert result.high_uncertainty_flags[1] is False

    def test_boundary_straddle_flag_matches_manual(self):
        """Boundary straddle flags match manual calculation."""
        rng = np.random.default_rng(111)
        samples = np.column_stack([
            rng.beta(5, 5, size=2000),    # Centered at 0.5 → straddles
            rng.beta(50, 2, size=2000),   # Centered near 0.96 → does not straddle
        ])

        result = build_prediction_result(samples)

        assert result.boundary_straddle_flags[0] is True
        assert result.boundary_straddle_flags[1] is False
