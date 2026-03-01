"""Side-by-side comparison of full GP and HSGP classifiers.

Fits both models on the same dataset and computes per-observation and
aggregate metrics quantifying how closely the HSGP approximation matches
the exact GP. This builds trust in the approximation before applying it
to larger datasets where the full GP is computationally infeasible.
"""

import logging

import numpy as np
from pydantic import BaseModel

from src.models.base import PredictionResult
from src.models.gp_classifier import GPClassifier
from src.models.hsgp_classifier import HSGPClassifier

logger = logging.getLogger(__name__)


class ComparisonResult(BaseModel):
    """Result of a full GP vs HSGP comparison on the same data.

    Attributes:
        gp_predictions: Training-set predictions from the full GP.
        hsgp_predictions: Training-set predictions from the HSGP.
        gp_predictions_test: Test-set predictions from the full GP.
        hsgp_predictions_test: Test-set predictions from the HSGP.
        rmse_posterior_means: RMSE between GP and HSGP posterior means
            on the training set. Lower values indicate better agreement.
        mean_ci_overlap: Mean overlap of 95% credible intervals between
            methods on the training set. 1.0 means perfect overlap.
        mean_absolute_diff: Mean absolute difference of posterior means
            on the training set.
        per_observation: Per-observation comparison data (training set).
            Each entry contains both models' posterior means, their
            absolute difference, and CI overlap for that observation.
    """

    model_config = {"arbitrary_types_allowed": True}

    gp_predictions: PredictionResult
    hsgp_predictions: PredictionResult
    gp_predictions_test: PredictionResult
    hsgp_predictions_test: PredictionResult
    rmse_posterior_means: float
    mean_ci_overlap: float
    mean_absolute_diff: float
    per_observation: list[dict]


class ComparisonRunner:
    """Runs both GP and HSGP on the same data and compares results.

    Args:
        gp_classifier: A configured (but not yet fitted) GPClassifier.
        hsgp_classifier: A configured (but not yet fitted) HSGPClassifier.
    """

    def __init__(
        self,
        gp_classifier: GPClassifier,
        hsgp_classifier: HSGPClassifier,
    ) -> None:
        self._gp = gp_classifier
        self._hsgp = hsgp_classifier

    def compare(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        **kwargs,
    ) -> ComparisonResult:
        """Fit both models and compute comparison metrics.

        Fits the full GP first, then the HSGP, both on the same data.
        Computes per-observation and aggregate metrics comparing the
        two sets of posterior predictive distributions.

        Args:
            X_train: Standardized training features (N_train x D).
            y_train: Binary training targets (N_train,), values in {0, 1}.
            X_test: Standardized test features (N_test x D).
            **kwargs: Additional keyword arguments forwarded to both
                classifiers' ``fit()`` methods.

        Returns:
            ComparisonResult with predictions from both models and
            agreement metrics.
        """
        logger.info("Starting comparison: fitting full GP...")
        self._gp.fit(X_train, y_train, X_test, **kwargs)

        logger.info("Starting comparison: fitting HSGP...")
        self._hsgp.fit(X_train, y_train, X_test, **kwargs)

        # Extract predictions
        gp_train = self._gp.predict_train()
        hsgp_train = self._hsgp.predict_train()
        gp_test = self._gp.predict_test()
        hsgp_test = self._hsgp.predict_test()

        # Compute aggregate metrics on training set
        gp_means = np.array(gp_train.posterior_mean)
        hsgp_means = np.array(hsgp_train.posterior_mean)

        rmse = float(np.sqrt(np.mean((gp_means - hsgp_means) ** 2)))
        mean_abs_diff = float(np.mean(np.abs(gp_means - hsgp_means)))

        # Per-observation comparison
        gp_ci_lower = np.array(gp_train.ci_95_lower)
        gp_ci_upper = np.array(gp_train.ci_95_upper)
        hsgp_ci_lower = np.array(hsgp_train.ci_95_lower)
        hsgp_ci_upper = np.array(hsgp_train.ci_95_upper)

        per_obs = []
        ci_overlaps = []

        for i in range(len(gp_means)):
            overlap = self._ci_overlap(
                gp_ci_lower[i], gp_ci_upper[i],
                hsgp_ci_lower[i], hsgp_ci_upper[i],
            )
            ci_overlaps.append(overlap)
            per_obs.append({
                "observation_index": i,
                "gp_posterior_mean": float(gp_means[i]),
                "hsgp_posterior_mean": float(hsgp_means[i]),
                "absolute_diff": float(abs(gp_means[i] - hsgp_means[i])),
                "ci_95_overlap": overlap,
            })

        mean_ci_overlap = float(np.mean(ci_overlaps))

        logger.info(
            "Comparison complete: RMSE=%.4f, mean_CI_overlap=%.4f, mean_abs_diff=%.4f",
            rmse, mean_ci_overlap, mean_abs_diff,
        )

        return ComparisonResult(
            gp_predictions=gp_train,
            hsgp_predictions=hsgp_train,
            gp_predictions_test=gp_test,
            hsgp_predictions_test=hsgp_test,
            rmse_posterior_means=rmse,
            mean_ci_overlap=mean_ci_overlap,
            mean_absolute_diff=mean_abs_diff,
            per_observation=per_obs,
        )

    @staticmethod
    def _ci_overlap(
        lower_a: float, upper_a: float,
        lower_b: float, upper_b: float,
    ) -> float:
        """Compute the overlap fraction of two credible intervals.

        Returns the length of the intersection divided by the length of
        the union. Returns 1.0 if both intervals are identical, 0.0 if
        they don't overlap at all.

        Args:
            lower_a: Lower bound of interval A.
            upper_a: Upper bound of interval A.
            lower_b: Lower bound of interval B.
            upper_b: Upper bound of interval B.

        Returns:
            Overlap fraction in [0, 1].
        """
        intersection_lower = max(lower_a, lower_b)
        intersection_upper = min(upper_a, upper_b)
        intersection_length = max(0.0, intersection_upper - intersection_lower)

        union_lower = min(lower_a, lower_b)
        union_upper = max(upper_a, upper_b)
        union_length = union_upper - union_lower

        if union_length <= 0.0:
            # Both intervals are degenerate (zero-width) and identical
            return 1.0

        return intersection_length / union_length
