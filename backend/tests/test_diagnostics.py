"""Tests for the standalone MCMC diagnostics module.

Uses synthetic ArviZ InferenceData objects (created via az.from_dict) to
test diagnostics extraction without running actual STAN models. The mock
data is constructed with known divergence counts, well-behaved chains
(for Rhat/ESS), and a realistic parameter structure matching the GP
classifiers (alpha scalar, rho vector).
"""

import arviz as az
import numpy as np
import pytest

from src.inference.diagnostics import DiagnosticsSummary, extract_diagnostics


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def healthy_idata() -> az.InferenceData:
    """InferenceData with well-mixed chains and zero divergences.

    2 chains, 500 draws each. Alpha (scalar) and rho (3-element vector)
    are drawn from stationary distributions so Rhat should be close to 1.0
    and ESS should be high relative to the number of draws.
    """
    rng = np.random.default_rng(42)
    n_chains, n_draws = 2, 500

    alpha = rng.normal(1.0, 0.1, size=(n_chains, n_draws))
    rho = rng.normal(1.0, 0.2, size=(n_chains, n_draws, 3))
    diverging = np.zeros((n_chains, n_draws), dtype=bool)

    return az.from_dict(
        posterior={"alpha": alpha, "rho": rho},
        sample_stats={"diverging": diverging},
    )


@pytest.fixture()
def divergent_idata() -> az.InferenceData:
    """InferenceData with exactly 5 divergent transitions.

    Chains are still well-behaved for Rhat/ESS purposes — only the
    divergence count matters for testing divergence extraction.
    """
    rng = np.random.default_rng(99)
    n_chains, n_draws = 2, 200

    alpha = rng.normal(1.0, 0.1, size=(n_chains, n_draws))
    rho = rng.normal(1.0, 0.2, size=(n_chains, n_draws, 2))
    diverging = np.zeros((n_chains, n_draws), dtype=bool)

    # Place 5 divergences: 3 in chain 0, 2 in chain 1
    diverging[0, 10] = True
    diverging[0, 50] = True
    diverging[0, 100] = True
    diverging[1, 30] = True
    diverging[1, 70] = True

    return az.from_dict(
        posterior={"alpha": alpha, "rho": rho},
        sample_stats={"diverging": diverging},
    )


@pytest.fixture()
def poorly_mixed_idata() -> az.InferenceData:
    """InferenceData where chains have different means, causing high Rhat.

    Chain 0 is centered at 1.0, chain 1 is centered at 5.0. This
    guarantees Rhat >> 1.0 for alpha, triggering a warning.
    """
    rng = np.random.default_rng(77)
    n_chains, n_draws = 2, 200

    alpha = np.zeros((n_chains, n_draws))
    alpha[0] = rng.normal(1.0, 0.01, size=n_draws)
    alpha[1] = rng.normal(5.0, 0.01, size=n_draws)

    rho = rng.normal(1.0, 0.2, size=(n_chains, n_draws, 2))
    diverging = np.zeros((n_chains, n_draws), dtype=bool)

    return az.from_dict(
        posterior={"alpha": alpha, "rho": rho},
        sample_stats={"diverging": diverging},
    )


# ---------------------------------------------------------------------------
# Tests: extract_diagnostics return type and structure
# ---------------------------------------------------------------------------


class TestExtractDiagnosticsStructure:
    """Tests that extract_diagnostics returns a properly structured summary."""

    def test_returns_diagnostics_summary(self, healthy_idata: az.InferenceData):
        """Returns a DiagnosticsSummary Pydantic model."""
        result = extract_diagnostics(healthy_idata)
        assert isinstance(result, DiagnosticsSummary)

    def test_has_rhat_field(self, healthy_idata: az.InferenceData):
        """Summary includes rhat as a dict of parameter -> value."""
        result = extract_diagnostics(healthy_idata)
        assert isinstance(result.rhat, dict)
        assert len(result.rhat) > 0

    def test_has_ess_bulk_field(self, healthy_idata: az.InferenceData):
        """Summary includes ess_bulk as a dict of parameter -> value."""
        result = extract_diagnostics(healthy_idata)
        assert isinstance(result.ess_bulk, dict)
        assert len(result.ess_bulk) > 0

    def test_has_ess_tail_field(self, healthy_idata: az.InferenceData):
        """Summary includes ess_tail as a dict of parameter -> value."""
        result = extract_diagnostics(healthy_idata)
        assert isinstance(result.ess_tail, dict)
        assert len(result.ess_tail) > 0

    def test_has_n_divergences(self, healthy_idata: az.InferenceData):
        """Summary includes n_divergences as an int."""
        result = extract_diagnostics(healthy_idata)
        assert isinstance(result.n_divergences, int)

    def test_has_warnings_list(self, healthy_idata: az.InferenceData):
        """Summary includes a warnings list."""
        result = extract_diagnostics(healthy_idata)
        assert isinstance(result.warnings, list)


# ---------------------------------------------------------------------------
# Tests: Rhat extraction
# ---------------------------------------------------------------------------


class TestExtractRhat:
    """Tests for Rhat extraction from InferenceData."""

    def test_healthy_rhat_near_one(self, healthy_idata: az.InferenceData):
        """Well-mixed chains produce Rhat close to 1.0."""
        result = extract_diagnostics(healthy_idata)

        assert "alpha" in result.rhat
        assert abs(result.rhat["alpha"] - 1.0) < 0.05

    def test_rhat_includes_all_parameters(self, healthy_idata: az.InferenceData):
        """Rhat is reported for alpha and each element of rho."""
        result = extract_diagnostics(healthy_idata)

        assert "alpha" in result.rhat
        # rho has 3 elements in the healthy fixture
        for d in range(3):
            assert f"rho[{d}]" in result.rhat

    def test_poorly_mixed_rhat_high(self, poorly_mixed_idata: az.InferenceData):
        """Chains with different means produce Rhat >> 1.0."""
        result = extract_diagnostics(poorly_mixed_idata)

        assert result.rhat["alpha"] > 1.1  # clearly not converged


# ---------------------------------------------------------------------------
# Tests: ESS extraction
# ---------------------------------------------------------------------------


class TestExtractESS:
    """Tests for effective sample size extraction."""

    def test_ess_bulk_positive(self, healthy_idata: az.InferenceData):
        """All ESS bulk values should be positive."""
        result = extract_diagnostics(healthy_idata)

        for param, val in result.ess_bulk.items():
            assert val > 0, f"ESS bulk for {param} is not positive"

    def test_ess_tail_positive(self, healthy_idata: az.InferenceData):
        """All ESS tail values should be positive."""
        result = extract_diagnostics(healthy_idata)

        for param, val in result.ess_tail.items():
            assert val > 0, f"ESS tail for {param} is not positive"

    def test_ess_includes_all_parameters(self, healthy_idata: az.InferenceData):
        """ESS is reported for the same parameters as Rhat."""
        result = extract_diagnostics(healthy_idata)

        assert set(result.ess_bulk.keys()) == set(result.rhat.keys())
        assert set(result.ess_tail.keys()) == set(result.rhat.keys())


# ---------------------------------------------------------------------------
# Tests: divergence counting
# ---------------------------------------------------------------------------


class TestCountDivergences:
    """Tests for divergence counting."""

    def test_zero_divergences(self, healthy_idata: az.InferenceData):
        """Healthy chains have zero divergences."""
        result = extract_diagnostics(healthy_idata)
        assert result.n_divergences == 0

    def test_exact_divergence_count(self, divergent_idata: az.InferenceData):
        """Counts exactly the number of divergent transitions set in the fixture."""
        result = extract_diagnostics(divergent_idata)
        assert result.n_divergences == 5


# ---------------------------------------------------------------------------
# Tests: warnings
# ---------------------------------------------------------------------------


class TestDiagnosticsSummaryWarnings:
    """Tests for the structured warnings in DiagnosticsSummary."""

    def test_no_warnings_for_healthy_chains(self, healthy_idata: az.InferenceData):
        """Healthy chains produce no warnings."""
        result = extract_diagnostics(healthy_idata)
        assert len(result.warnings) == 0

    def test_warning_for_divergences(self, divergent_idata: az.InferenceData):
        """Divergent transitions trigger a warning."""
        result = extract_diagnostics(divergent_idata)

        divergence_warnings = [w for w in result.warnings if "divergen" in w.lower()]
        assert len(divergence_warnings) > 0

    def test_warning_for_high_rhat(self, poorly_mixed_idata: az.InferenceData):
        """High Rhat triggers a warning."""
        result = extract_diagnostics(poorly_mixed_idata)

        rhat_warnings = [w for w in result.warnings if "rhat" in w.lower()]
        assert len(rhat_warnings) > 0

    def test_warning_for_low_ess(self):
        """Very short chains with few effective samples trigger an ESS warning."""
        rng = np.random.default_rng(55)
        n_chains, n_draws = 2, 20  # very few draws

        # Autocorrelated chain — each draw is close to the previous
        alpha = np.zeros((n_chains, n_draws))
        for c in range(n_chains):
            alpha[c, 0] = rng.normal(1.0, 0.1)
            for t in range(1, n_draws):
                alpha[c, t] = 0.99 * alpha[c, t - 1] + 0.01 * rng.normal()

        rho = rng.normal(1.0, 0.2, size=(n_chains, n_draws, 1))
        diverging = np.zeros((n_chains, n_draws), dtype=bool)

        idata = az.from_dict(
            posterior={"alpha": alpha, "rho": rho},
            sample_stats={"diverging": diverging},
        )
        result = extract_diagnostics(idata)

        ess_warnings = [w for w in result.warnings if "ess" in w.lower()]
        assert len(ess_warnings) > 0
