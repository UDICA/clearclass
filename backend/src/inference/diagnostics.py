"""Standalone MCMC diagnostics extraction.

Provides a single entry point for extracting Rhat, ESS, divergence counts,
and structured warnings from an ArviZ InferenceData object. Designed to
be called from the API layer without requiring a classifier instance —
useful for inspecting stored inference results or re-checking diagnostics
after the fitting session is over.
"""

import arviz as az
import numpy as np
from pydantic import BaseModel

# Thresholds for generating diagnostic warnings. These are standard
# recommendations from the Bayesian workflow literature (Vehtari et al., 2021).
_RHAT_THRESHOLD = 1.01
_ESS_BULK_MIN = 100
_ESS_TAIL_MIN = 100


class DiagnosticsSummary(BaseModel):
    """Structured MCMC diagnostics summary.

    Attributes:
        rhat: Rhat convergence diagnostic per parameter.
            Values close to 1.0 indicate convergence; above 1.01 is
            cause for concern.
        ess_bulk: Bulk effective sample size per parameter.
            Measures how many independent samples the chains contain
            for estimating the central tendency.
        ess_tail: Tail effective sample size per parameter.
            Measures how many independent samples the chains contain
            for estimating tail quantiles (credible interval bounds).
        n_divergences: Total number of divergent transitions across
            all chains. Any divergences indicate potential bias in
            the posterior approximation.
        warnings: Human-readable diagnostic warnings. Empty if all
            diagnostics look healthy.
    """

    rhat: dict[str, float]
    ess_bulk: dict[str, float]
    ess_tail: dict[str, float]
    n_divergences: int
    warnings: list[str]


def extract_diagnostics(idata: az.InferenceData) -> DiagnosticsSummary:
    """Extract MCMC diagnostics from an ArviZ InferenceData object.

    Computes Rhat, bulk ESS, and tail ESS for all posterior parameters,
    counts divergent transitions from sample_stats, and generates
    warnings for any values outside healthy ranges.

    Args:
        idata: ArviZ InferenceData with ``posterior`` and ``sample_stats``
            groups. The posterior should contain the model parameters
            (e.g., ``alpha``, ``rho``). The sample_stats group should
            contain a ``diverging`` variable.

    Returns:
        DiagnosticsSummary with per-parameter diagnostics and warnings.
    """
    # Compute ArviZ diagnostics
    rhat_dataset = az.rhat(idata)
    ess_bulk_dataset = az.ess(idata, method="bulk")
    ess_tail_dataset = az.ess(idata, method="tail")

    # Flatten into parameter -> value dicts
    rhat_dict = _flatten_diagnostic_dataset(rhat_dataset)
    ess_bulk_dict = _flatten_diagnostic_dataset(ess_bulk_dataset)
    ess_tail_dict = _flatten_diagnostic_dataset(ess_tail_dataset)

    # Count divergences
    n_divergences = _count_divergences(idata)

    # Generate warnings
    warnings = _build_warnings(rhat_dict, ess_bulk_dict, ess_tail_dict, n_divergences)

    return DiagnosticsSummary(
        rhat=rhat_dict,
        ess_bulk=ess_bulk_dict,
        ess_tail=ess_tail_dict,
        n_divergences=n_divergences,
        warnings=warnings,
    )


def _flatten_diagnostic_dataset(dataset: object) -> dict[str, float]:
    """Flatten an ArviZ diagnostic Dataset into a parameter -> value dict.

    Scalar parameters produce one entry (e.g., ``"alpha": 1.001``).
    Vector parameters are expanded with indexing (e.g., ``"rho[0]": 1.002``).

    Args:
        dataset: xarray Dataset from az.rhat(), az.ess(), etc.

    Returns:
        Flat dict mapping parameter names to float values.
    """
    result: dict[str, float] = {}

    for var_name in dataset.data_vars:
        values = dataset[var_name].values
        if values.ndim == 0:
            # Scalar parameter
            result[var_name] = float(values)
        elif values.ndim == 1:
            # Vector parameter — expand each element
            for idx in range(values.shape[0]):
                result[f"{var_name}[{idx}]"] = float(values[idx])
        else:
            # Multi-dimensional parameter (e.g., beta in HSGP is M x D).
            # Flatten with comma-separated indices.
            flat = values.flatten()
            for flat_idx in range(flat.size):
                multi_idx = np.unravel_index(flat_idx, values.shape)
                idx_str = ",".join(str(i) for i in multi_idx)
                result[f"{var_name}[{idx_str}]"] = float(flat[flat_idx])

    return result


def _count_divergences(idata: az.InferenceData) -> int:
    """Count total divergent transitions across all chains.

    Args:
        idata: ArviZ InferenceData with a ``sample_stats`` group.

    Returns:
        Total number of divergent transitions. Returns 0 if
        sample_stats or diverging is not present.
    """
    if not hasattr(idata, "sample_stats"):
        return 0

    if "diverging" not in idata.sample_stats:
        return 0

    return int(np.sum(idata.sample_stats["diverging"].values))


def _build_warnings(
    rhat: dict[str, float],
    ess_bulk: dict[str, float],
    ess_tail: dict[str, float],
    n_divergences: int,
) -> list[str]:
    """Generate human-readable diagnostic warnings.

    Args:
        rhat: Per-parameter Rhat values.
        ess_bulk: Per-parameter bulk ESS values.
        ess_tail: Per-parameter tail ESS values.
        n_divergences: Total divergence count.

    Returns:
        List of warning strings. Empty if all diagnostics are healthy.
    """
    warnings: list[str] = []

    # Divergences
    if n_divergences > 0:
        warnings.append(
            f"{n_divergences} divergent transition(s) detected. "
            "Results may be biased — consider reparameterization or "
            "increasing adapt_delta."
        )

    # Rhat
    bad_rhat = {p: v for p, v in rhat.items() if v > _RHAT_THRESHOLD}
    if bad_rhat:
        params = ", ".join(f"{p} ({v:.3f})" for p, v in bad_rhat.items())
        warnings.append(
            f"Rhat > {_RHAT_THRESHOLD} for: {params}. "
            "Chains may not have converged — consider running longer."
        )

    # ESS bulk
    low_ess_bulk = {p: v for p, v in ess_bulk.items() if v < _ESS_BULK_MIN}
    if low_ess_bulk:
        params = ", ".join(f"{p} ({v:.0f})" for p, v in low_ess_bulk.items())
        warnings.append(
            f"Low bulk ESS (< {_ESS_BULK_MIN}) for: {params}. "
            "Posterior mean estimates may be unreliable."
        )

    # ESS tail
    low_ess_tail = {p: v for p, v in ess_tail.items() if v < _ESS_TAIL_MIN}
    if low_ess_tail:
        params = ", ".join(f"{p} ({v:.0f})" for p, v in low_ess_tail.items())
        warnings.append(
            f"Low tail ESS (< {_ESS_TAIL_MIN}) for: {params}. "
            "Credible interval estimates may be unreliable."
        )

    return warnings
