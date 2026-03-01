"""Hilbert Space approximate GP binary classifier.

Wraps the hsgp_bernoulli.stan model via CmdStanPy, providing a clean
Python interface for fitting, prediction, and diagnostics. Uses the HSGP
basis function approximation to avoid the O(N^3) cost of the full GP
covariance matrix — suitable for datasets of any size.
"""

import logging
import time
from pathlib import Path

import arviz as az
import numpy as np
from cmdstanpy import CmdStanModel

from src.models.base import BaseClassifier, FitResult, PredictionResult

logger = logging.getLogger(__name__)

# Default STAN model path, relative to this package
_DEFAULT_STAN_FILE = Path(__file__).resolve().parent.parent / "stan" / "hsgp_bernoulli.stan"


class HSGPClassifier(BaseClassifier):
    """Hilbert Space approximate GP binary classifier with ARD kernel.

    Fits a Bernoulli-logit GP with a squared-exponential ARD kernel via
    MCMC (NUTS) in STAN, using the HSGP basis function approximation.
    Scales linearly in the number of observations instead of O(N^3).

    Args:
        stan_file: Path to the ``.stan`` model file. If None, uses the
            default ``hsgp_bernoulli.stan`` shipped with this package.
        chains: Number of MCMC chains to run.
        warmup: Number of warmup (burn-in) iterations per chain.
        samples: Number of post-warmup draws per chain.
        m_basis: Number of basis functions per dimension. More basis
            functions improve the approximation quality at the cost of
            more parameters. 20 is a reasonable default for most problems.
        l_factor: Boundary factor for the HSGP domain. The approximation
            domain extends to ``l_factor * max(|X[:,d]|)`` per dimension.
            1.5 extends 50% past the data range, preventing boundary
            artifacts without wasting basis functions on empty regions.
    """

    def __init__(
        self,
        stan_file: Path | None = None,
        chains: int = 4,
        warmup: int = 1000,
        samples: int = 1000,
        m_basis: int = 20,
        l_factor: float = 1.5,
    ) -> None:
        self._stan_file = stan_file or _DEFAULT_STAN_FILE
        self._chains = chains
        self._warmup = warmup
        self._samples = samples
        self._m_basis = m_basis
        self._l_factor = l_factor

        self._model: CmdStanModel | None = None
        self._fit = None  # CmdStanMCMC result
        self._inference_data: az.InferenceData | None = None
        self._p_train: np.ndarray | None = None  # shape (n_draws, N_train)
        self._p_test: np.ndarray | None = None  # shape (n_draws, N_test)
        self._n_features: int = 0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        **kwargs,
    ) -> FitResult:
        """Fit the HSGP classifier via MCMC.

        Compiles the STAN model (if not cached), prepares the data dict
        including HSGP-specific fields (M, L_factor), runs NUTS sampling,
        and extracts posterior predictive quantities.

        Args:
            X_train: Standardized training features (N_train x D).
            y_train: Binary training targets (N_train,), values in {0, 1}.
            X_test: Standardized test features (N_test x D).
            **kwargs: Additional keyword arguments forwarded to
                ``CmdStanModel.sample()``.

        Returns:
            FitResult containing ArviZ InferenceData and MCMC summary info.
        """
        self._n_features = X_train.shape[1]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        logger.info(
            "Fitting HSGP classifier: N_train=%d, N_test=%d, D=%d, M=%d, L_factor=%.2f",
            n_train, n_test, self._n_features, self._m_basis, self._l_factor,
        )

        # Compile (or load cached) STAN model
        self._model = CmdStanModel(stan_file=str(self._stan_file))

        # Prepare data dict for STAN — includes HSGP-specific fields
        stan_data = {
            "N": n_train,
            "D": self._n_features,
            "X": X_train.tolist(),
            "y": y_train.astype(int).tolist(),
            "N_test": n_test,
            "X_test": X_test.tolist(),
            "M": self._m_basis,
            "L_factor": self._l_factor,
        }

        # Run MCMC
        start_time = time.monotonic()
        self._fit = self._model.sample(
            data=stan_data,
            chains=self._chains,
            iter_warmup=self._warmup,
            iter_sampling=self._samples,
            show_console=False,
            **kwargs,
        )
        elapsed = time.monotonic() - start_time

        logger.info("MCMC sampling completed in %.1f seconds", elapsed)

        # Extract generated quantities (p_train, p_test) directly from
        # the CmdStan fit. These are posterior predictive probabilities
        # computed in the generated quantities block of the STAN model.
        self._p_train = self._fit.stan_variable("p_train")  # (n_draws, N_train)
        self._p_test = self._fit.stan_variable("p_test")    # (n_draws, N_test)

        # Convert to ArviZ for diagnostics
        self._inference_data = az.from_cmdstanpy(posterior=self._fit)

        # Count divergences across all chains
        n_divergences = 0
        sampler_diag = self._fit.method_variables()
        if "divergent__" in sampler_diag:
            n_divergences = int(np.sum(sampler_diag["divergent__"]))

        if n_divergences > 0:
            logger.warning(
                "%d divergent transitions detected. Results may be unreliable.",
                n_divergences,
            )

        return FitResult(
            inference_data=self._inference_data,
            fit_time_seconds=elapsed,
            n_divergences=n_divergences,
            n_chains=self._chains,
            n_samples_per_chain=self._samples,
        )

    def predict_train(self) -> PredictionResult:
        """Get posterior predictive distributions for training observations.

        Returns:
            PredictionResult with per-observation summaries for the training set.

        Raises:
            RuntimeError: If called before ``fit()``.
        """
        if self._p_train is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        return self._build_prediction_result(self._p_train)

    def predict_test(self) -> PredictionResult:
        """Get posterior predictive distributions for test observations.

        Returns:
            PredictionResult with per-observation summaries for the test set.

        Raises:
            RuntimeError: If called before ``fit()``.
        """
        if self._p_test is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        return self._build_prediction_result(self._p_test)

    def get_feature_relevance(self) -> dict:
        """Extract ARD length-scale posteriors per feature.

        Returns a summary of the posterior distribution over each per-feature
        length-scale parameter (``rho``). Shorter length-scales indicate
        features where the classification function varies more rapidly,
        meaning the feature is more informative.

        Returns:
            Dict with key ``"length_scales"``, a list of per-feature dicts
            containing ``feature_index``, ``mean``, ``median``,
            ``ci_95_lower``, ``ci_95_upper``, and ``samples``.

        Raises:
            RuntimeError: If called before ``fit()``.
        """
        if self._fit is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        # rho has shape (n_draws, D)
        rho_samples = self._fit.stan_variable("rho")

        length_scales = []
        for d in range(self._n_features):
            samples_d = rho_samples[:, d]
            length_scales.append({
                "feature_index": d,
                "mean": float(np.mean(samples_d)),
                "median": float(np.median(samples_d)),
                "ci_95_lower": float(np.percentile(samples_d, 2.5)),
                "ci_95_upper": float(np.percentile(samples_d, 97.5)),
                "samples": samples_d.tolist(),
            })

        return {"length_scales": length_scales}

    def get_diagnostics(self) -> dict:
        """Get MCMC diagnostics for key model parameters.

        Uses ArviZ to compute Rhat and effective sample sizes for the
        signal variance (``alpha``), per-feature length-scales (``rho``),
        and basis function weights (``beta``).

        Returns:
            Dict with keys ``"rhat"``, ``"ess_bulk"``, ``"ess_tail"``,
            ``"n_divergences"``, ``"n_max_treedepth"``.

        Raises:
            RuntimeError: If called before ``fit()``.
        """
        if self._inference_data is None or self._fit is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        # Compute Rhat and ESS via ArviZ
        rhat_data = az.rhat(self._inference_data)
        ess_bulk_data = az.ess(self._inference_data, method="bulk")
        ess_tail_data = az.ess(self._inference_data, method="tail")

        # Extract scalar diagnostics for key parameters
        rhat_dict = {}
        ess_bulk_dict = {}
        ess_tail_dict = {}

        # alpha (signal variance) — scalar parameter
        if "alpha" in rhat_data:
            rhat_dict["alpha"] = float(rhat_data["alpha"].values)
            ess_bulk_dict["alpha"] = float(ess_bulk_data["alpha"].values)
            ess_tail_dict["alpha"] = float(ess_tail_data["alpha"].values)

        # rho (per-feature length-scales) — vector parameter
        if "rho" in rhat_data:
            rho_rhat = rhat_data["rho"].values
            rho_ess_bulk = ess_bulk_data["rho"].values
            rho_ess_tail = ess_tail_data["rho"].values
            for d in range(len(rho_rhat)):
                key = f"rho[{d}]"
                rhat_dict[key] = float(rho_rhat[d])
                ess_bulk_dict[key] = float(rho_ess_bulk[d])
                ess_tail_dict[key] = float(rho_ess_tail[d])

        # Divergences and max treedepth
        sampler_diag = self._fit.method_variables()
        n_divergences = 0
        n_max_treedepth = 0
        if "divergent__" in sampler_diag:
            n_divergences = int(np.sum(sampler_diag["divergent__"]))
        if "treedepth__" in sampler_diag:
            max_td = self._fit.metadata.cmdstan_config.get("max_depth", 10)
            n_max_treedepth = int(np.sum(sampler_diag["treedepth__"] >= max_td))

        return {
            "rhat": rhat_dict,
            "ess_bulk": ess_bulk_dict,
            "ess_tail": ess_tail_dict,
            "n_divergences": n_divergences,
            "n_max_treedepth": n_max_treedepth,
        }

    @staticmethod
    def _build_prediction_result(samples: np.ndarray) -> PredictionResult:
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
