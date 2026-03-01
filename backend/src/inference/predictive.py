"""Standalone predictive distribution utilities.

Provides reusable functions for computing credible intervals, uncertainty
flags, and assembling PredictionResult objects from raw posterior samples.
These functions are independent of any classifier instance — the API layer
can call them to recompute intervals at different thresholds or from stored
posterior samples without keeping a fitted model in memory.
"""

import numpy as np

from src.models.base import PredictionResult


def compute_credible_intervals(
    samples: np.ndarray,
    levels: list[int] | None = None,
) -> dict[str, dict[str, list[float]]]:
    """Compute credible intervals from posterior samples.

    For each requested level, computes symmetric quantile-based credible
    intervals. A level of 95 uses the 2.5th and 97.5th percentiles, a
    level of 80 uses the 10th and 90th, etc.

    Args:
        samples: Array of shape (n_draws, n_obs) with posterior samples.
        levels: List of credible interval widths as integers (e.g., [50, 80, 95]).
            Defaults to [50, 80, 95].

    Returns:
        Dict keyed by level as string (e.g., "95"), each mapping to a dict
        with "lower" and "upper" keys containing lists of floats.
    """
    if levels is None:
        levels = [50, 80, 95]

    result: dict[str, dict[str, list[float]]] = {}

    for level in levels:
        tail = (100 - level) / 2.0
        lower = np.percentile(samples, tail, axis=0)
        upper = np.percentile(samples, 100 - tail, axis=0)
        result[str(level)] = {
            "lower": lower.tolist(),
            "upper": upper.tolist(),
        }

    return result


def flag_high_uncertainty(
    ci_lower: np.ndarray,
    ci_upper: np.ndarray,
    threshold: float = 0.4,
) -> np.ndarray:
    """Flag observations where the credible interval width exceeds a threshold.

    An observation is flagged when the model has limited confidence in
    the prediction — the posterior predictive distribution is spread
    over a wide range of probabilities.

    Args:
        ci_lower: Lower bounds of the credible interval (n_obs,).
        ci_upper: Upper bounds of the credible interval (n_obs,).
        threshold: Width above which an observation is flagged. Default 0.4.

    Returns:
        Boolean array of shape (n_obs,) — True where CI width > threshold.
    """
    width = ci_upper - ci_lower
    return width > threshold


def flag_boundary_straddle(
    ci_lower: np.ndarray,
    ci_upper: np.ndarray,
    boundary: float = 0.5,
) -> np.ndarray:
    """Flag observations whose credible interval straddles a decision boundary.

    An observation straddles the boundary when its credible interval has
    the lower bound strictly below and the upper bound strictly above the
    boundary. This means the model cannot confidently assign a class at
    this threshold.

    Args:
        ci_lower: Lower bounds of the credible interval (n_obs,).
        ci_upper: Upper bounds of the credible interval (n_obs,).
        boundary: Decision threshold. Default 0.5.

    Returns:
        Boolean array of shape (n_obs,) — True where CI straddles the boundary.
    """
    return (ci_lower < boundary) & (ci_upper > boundary)


def build_prediction_result(
    samples: np.ndarray,
    threshold: float = 0.5,
) -> PredictionResult:
    """Assemble a PredictionResult from raw posterior predictive samples.

    Computes posterior mean, median, credible intervals at 50/80/95%
    levels, and flags observations with high uncertainty or that straddle
    the given decision threshold.

    This is the standalone equivalent of ``BaseClassifier._build_prediction_result``,
    parameterized so the API layer can recompute at different thresholds
    without re-fitting the model.

    Args:
        samples: Array of shape (n_draws, n_obs) with values in [0, 1].
        threshold: Decision boundary for straddle detection. Default 0.5.

    Returns:
        PredictionResult with summary statistics and uncertainty flags.
    """
    posterior_mean = np.mean(samples, axis=0)
    posterior_median = np.median(samples, axis=0)

    intervals = compute_credible_intervals(samples, levels=[50, 80, 95])

    ci_95_lower = np.array(intervals["95"]["lower"])
    ci_95_upper = np.array(intervals["95"]["upper"])

    high_unc = flag_high_uncertainty(ci_95_lower, ci_95_upper)
    straddle = flag_boundary_straddle(ci_95_lower, ci_95_upper, boundary=threshold)

    return PredictionResult(
        posterior_mean=posterior_mean.tolist(),
        posterior_median=posterior_median.tolist(),
        ci_50_lower=intervals["50"]["lower"],
        ci_50_upper=intervals["50"]["upper"],
        ci_80_lower=intervals["80"]["lower"],
        ci_80_upper=intervals["80"]["upper"],
        ci_95_lower=intervals["95"]["lower"],
        ci_95_upper=intervals["95"]["upper"],
        posterior_samples=samples,
        high_uncertainty_flags=high_unc.tolist(),
        boundary_straddle_flags=straddle.tolist(),
    )
