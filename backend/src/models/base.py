"""Abstract base class and result models for GP binary classifiers.

Defines the interface that both the full GP and HSGP classifiers implement,
plus the Pydantic models that standardize what model fitting and prediction
return. Any classifier in this project must inherit from BaseClassifier and
produce FitResult / PredictionResult objects.
"""

from abc import ABC, abstractmethod

import numpy as np
from pydantic import BaseModel


class FitResult(BaseModel):
    """Result of model fitting via MCMC.

    Attributes:
        inference_data: ArviZ InferenceData object containing posterior samples
            and diagnostics. Typed as ``object`` to avoid Pydantic serialization
            issues with ArviZ types.
        fit_time_seconds: Wall-clock time for MCMC sampling (excludes compilation).
        n_divergences: Total number of divergent transitions across all chains.
        n_chains: Number of MCMC chains that were run.
        n_samples_per_chain: Number of post-warmup draws per chain.
    """

    model_config = {"arbitrary_types_allowed": True}

    inference_data: object
    fit_time_seconds: float
    n_divergences: int
    n_chains: int
    n_samples_per_chain: int


class PredictionResult(BaseModel):
    """Per-observation predictive distributions.

    All list fields are parallel arrays of length N (one entry per observation).
    Credible intervals are computed from the posterior predictive samples.

    Attributes:
        posterior_mean: Mean of the posterior predictive P(y=1|x) for each observation.
        posterior_median: Median of the posterior predictive P(y=1|x) for each observation.
        ci_50_lower: Lower bound of the 50% credible interval.
        ci_50_upper: Upper bound of the 50% credible interval.
        ci_80_lower: Lower bound of the 80% credible interval.
        ci_80_upper: Upper bound of the 80% credible interval.
        ci_95_lower: Lower bound of the 95% credible interval.
        ci_95_upper: Upper bound of the 95% credible interval.
        posterior_samples: Full posterior samples as ndarray of shape (n_samples, n_obs).
            Typed as ``object`` to avoid Pydantic serialization issues with numpy arrays.
        high_uncertainty_flags: True where the 95% CI width exceeds 0.4, indicating
            the model has limited confidence in the prediction.
        boundary_straddle_flags: True where the 95% CI straddles the 0.5 decision
            boundary, meaning the model cannot confidently assign a class.
    """

    model_config = {"arbitrary_types_allowed": True}

    posterior_mean: list[float]
    posterior_median: list[float]
    ci_50_lower: list[float]
    ci_50_upper: list[float]
    ci_80_lower: list[float]
    ci_80_upper: list[float]
    ci_95_lower: list[float]
    ci_95_upper: list[float]
    posterior_samples: object  # np.ndarray (n_samples x n_obs)
    high_uncertainty_flags: list[bool]
    boundary_straddle_flags: list[bool]


class BaseClassifier(ABC):
    """Abstract base for GP binary classifiers.

    Both the full GP (exact) and HSGP (approximate) classifiers implement
    this interface. The contract ensures that any classifier can be swapped
    in without changing the downstream code that consumes results.
    """

    @staticmethod
    def _build_prediction_result(samples: np.ndarray) -> "PredictionResult":
        """Build a PredictionResult from posterior predictive samples.

        Args:
            samples: Array of shape (n_draws, n_obs) with values in [0, 1].

        Returns:
            PredictionResult with summary statistics and uncertainty flags.
        """
        posterior_mean = np.mean(samples, axis=0)
        posterior_median = np.median(samples, axis=0)

        ci_50_lower = np.percentile(samples, 25, axis=0)
        ci_50_upper = np.percentile(samples, 75, axis=0)
        ci_80_lower = np.percentile(samples, 10, axis=0)
        ci_80_upper = np.percentile(samples, 90, axis=0)
        ci_95_lower = np.percentile(samples, 2.5, axis=0)
        ci_95_upper = np.percentile(samples, 97.5, axis=0)

        # Flag high uncertainty: 95% CI width exceeds 0.4
        ci_95_width = ci_95_upper - ci_95_lower
        high_uncertainty = ci_95_width > 0.4

        # Flag boundary straddle: 95% CI crosses the 0.5 decision threshold
        boundary_straddle = (ci_95_lower < 0.5) & (ci_95_upper > 0.5)

        return PredictionResult(
            posterior_mean=posterior_mean.tolist(),
            posterior_median=posterior_median.tolist(),
            ci_50_lower=ci_50_lower.tolist(),
            ci_50_upper=ci_50_upper.tolist(),
            ci_80_lower=ci_80_lower.tolist(),
            ci_80_upper=ci_80_upper.tolist(),
            ci_95_lower=ci_95_lower.tolist(),
            ci_95_upper=ci_95_upper.tolist(),
            posterior_samples=samples,
            high_uncertainty_flags=high_uncertainty.tolist(),
            boundary_straddle_flags=boundary_straddle.tolist(),
        )

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        **kwargs,
    ) -> FitResult:
        """Fit the model via MCMC sampling.

        Args:
            X_train: Standardized training feature matrix (N_train x D).
            y_train: Binary training targets (N_train,).
            X_test: Standardized test feature matrix (N_test x D).
            **kwargs: Additional sampler arguments passed to CmdStanPy.

        Returns:
            FitResult with posterior samples and MCMC diagnostics.
        """
        ...

    @abstractmethod
    def predict_train(self) -> PredictionResult:
        """Get predictive distributions for training observations.

        Must be called after ``fit()``.

        Returns:
            PredictionResult with per-observation posterior summaries for
            the training set.
        """
        ...

    @abstractmethod
    def predict_test(self) -> PredictionResult:
        """Get predictive distributions for test observations.

        Must be called after ``fit()``.

        Returns:
            PredictionResult with per-observation posterior summaries for
            the test set.
        """
        ...

    @abstractmethod
    def get_feature_relevance(self) -> dict:
        """Extract ARD length-scale posteriors per feature.

        Shorter length-scales indicate more relevant features. Returns
        summary statistics of the posterior distribution over each
        length-scale parameter.

        Returns:
            Dictionary mapping feature indices to length-scale summaries
            (mean, median, credible intervals, raw samples).
        """
        ...

    @abstractmethod
    def get_diagnostics(self) -> dict:
        """Get MCMC diagnostics.

        Returns:
            Dictionary containing Rhat values, effective sample sizes (ESS),
            and divergence counts for key model parameters.
        """
        ...
