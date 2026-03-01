"""Tests for the standalone feature relevance module.

Uses synthetic ArviZ InferenceData objects (created via az.from_dict) to
test length-scale extraction and feature ranking without running STAN.
The mock data is constructed with known posterior distributions for the
rho (per-feature length-scale) parameters.
"""

import arviz as az
import numpy as np
import pytest

from src.inference.feature_relevance import (
    FeatureRelevance,
    extract_length_scales,
    rank_features,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def three_feature_idata() -> az.InferenceData:
    """InferenceData with 3 features and distinct length-scale posteriors.

    Feature 0: rho ~ N(0.5, 0.05)  — short length-scale → most relevant
    Feature 1: rho ~ N(2.0, 0.2)   — long length-scale → least relevant
    Feature 2: rho ~ N(1.0, 0.1)   — medium length-scale → middle
    """
    rng = np.random.default_rng(42)
    n_chains, n_draws = 2, 500

    rho = np.zeros((n_chains, n_draws, 3))
    rho[:, :, 0] = rng.normal(0.5, 0.05, size=(n_chains, n_draws))
    rho[:, :, 1] = rng.normal(2.0, 0.2, size=(n_chains, n_draws))
    rho[:, :, 2] = rng.normal(1.0, 0.1, size=(n_chains, n_draws))

    # Ensure all positive (length-scales must be > 0)
    rho = np.abs(rho)

    alpha = rng.normal(1.0, 0.1, size=(n_chains, n_draws))
    diverging = np.zeros((n_chains, n_draws), dtype=bool)

    return az.from_dict(
        posterior={"alpha": alpha, "rho": rho},
        sample_stats={"diverging": diverging},
    )


@pytest.fixture()
def feature_names_3() -> list[str]:
    """Feature names for the three-feature fixture."""
    return ["tenure_months", "monthly_spend", "support_tickets"]


@pytest.fixture()
def single_feature_idata() -> az.InferenceData:
    """InferenceData with a single feature."""
    rng = np.random.default_rng(99)
    n_chains, n_draws = 2, 200

    rho = np.abs(rng.normal(1.5, 0.15, size=(n_chains, n_draws, 1)))
    alpha = rng.normal(1.0, 0.1, size=(n_chains, n_draws))
    diverging = np.zeros((n_chains, n_draws), dtype=bool)

    return az.from_dict(
        posterior={"alpha": alpha, "rho": rho},
        sample_stats={"diverging": diverging},
    )


# ---------------------------------------------------------------------------
# Tests: extract_length_scales
# ---------------------------------------------------------------------------


class TestExtractLengthScales:
    """Tests for extract_length_scales."""

    def test_returns_feature_relevance_model(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """Returns a FeatureRelevance Pydantic model."""
        result = extract_length_scales(three_feature_idata, feature_names_3)
        assert isinstance(result, FeatureRelevance)

    def test_one_entry_per_feature(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """Returns one LengthScaleStats per feature."""
        result = extract_length_scales(three_feature_idata, feature_names_3)
        assert len(result.features) == 3

    def test_feature_names_preserved(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """Feature names from the input are preserved in the output."""
        result = extract_length_scales(three_feature_idata, feature_names_3)
        names = [f.feature_name for f in result.features]
        assert names == feature_names_3

    def test_mean_and_median_positive(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """All mean and median values are positive (length-scales must be)."""
        result = extract_length_scales(three_feature_idata, feature_names_3)
        for feature in result.features:
            assert feature.mean > 0, f"Mean for {feature.feature_name} is not positive"
            assert feature.median > 0, f"Median for {feature.feature_name} is not positive"

    def test_credible_interval_bounds(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """95% CI lower < median < 95% CI upper."""
        result = extract_length_scales(three_feature_idata, feature_names_3)
        for feature in result.features:
            assert feature.ci_95_lower < feature.median
            assert feature.median < feature.ci_95_upper

    def test_known_posterior_means(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """Posterior means match the known generating distributions."""
        result = extract_length_scales(three_feature_idata, feature_names_3)

        # Feature 0: generated from N(0.5, 0.05) → abs → mean close to 0.5
        assert abs(result.features[0].mean - 0.5) < 0.1
        # Feature 1: generated from N(2.0, 0.2) → abs → mean close to 2.0
        assert abs(result.features[1].mean - 2.0) < 0.2
        # Feature 2: generated from N(1.0, 0.1) → abs → mean close to 1.0
        assert abs(result.features[2].mean - 1.0) < 0.1

    def test_samples_included(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """Raw posterior samples are included in each feature entry."""
        result = extract_length_scales(three_feature_idata, feature_names_3)
        for feature in result.features:
            assert feature.samples is not None
            assert len(feature.samples) > 0
            # Should have n_chains * n_draws samples
            assert len(feature.samples) == 2 * 500

    def test_single_feature(self, single_feature_idata: az.InferenceData):
        """Works correctly with a single feature."""
        result = extract_length_scales(single_feature_idata, ["only_feature"])
        assert len(result.features) == 1
        assert result.features[0].feature_name == "only_feature"
        assert result.features[0].mean > 0


# ---------------------------------------------------------------------------
# Tests: rank_features
# ---------------------------------------------------------------------------


class TestRankFeatures:
    """Tests for rank_features."""

    def test_rank_order(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """Shorter length-scale = higher rank (more relevant).

        Feature 0 (rho ~0.5) should rank first (most relevant).
        Feature 2 (rho ~1.0) should rank second.
        Feature 1 (rho ~2.0) should rank last (least relevant).
        """
        relevance = extract_length_scales(three_feature_idata, feature_names_3)
        ranked = rank_features(relevance)

        assert len(ranked) == 3
        assert ranked[0]["feature_name"] == "tenure_months"     # rho ~0.5
        assert ranked[1]["feature_name"] == "support_tickets"   # rho ~1.0
        assert ranked[2]["feature_name"] == "monthly_spend"     # rho ~2.0

    def test_rank_field_present(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """Each entry in the ranked list has a rank field (1-indexed)."""
        relevance = extract_length_scales(three_feature_idata, feature_names_3)
        ranked = rank_features(relevance)

        for i, entry in enumerate(ranked):
            assert "rank" in entry
            assert entry["rank"] == i + 1

    def test_median_length_scale_present(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """Each ranked entry includes the median length-scale used for sorting."""
        relevance = extract_length_scales(three_feature_idata, feature_names_3)
        ranked = rank_features(relevance)

        for entry in ranked:
            assert "median_length_scale" in entry
            assert entry["median_length_scale"] > 0

    def test_ranked_medians_ascending(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """Median length-scales in the ranked list are in ascending order."""
        relevance = extract_length_scales(three_feature_idata, feature_names_3)
        ranked = rank_features(relevance)

        medians = [entry["median_length_scale"] for entry in ranked]
        for i in range(len(medians) - 1):
            assert medians[i] <= medians[i + 1], (
                f"Rank {i+1} (median={medians[i]}) > rank {i+2} (median={medians[i+1]})"
            )


# ---------------------------------------------------------------------------
# Tests: feature_relevance_with_names (integration)
# ---------------------------------------------------------------------------


class TestFeatureRelevanceWithNames:
    """Integration test: feature names flow through extract → rank pipeline."""

    def test_names_in_ranked_output(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """Feature names appear in the ranked output dicts."""
        relevance = extract_length_scales(three_feature_idata, feature_names_3)
        ranked = rank_features(relevance)

        ranked_names = [entry["feature_name"] for entry in ranked]
        assert set(ranked_names) == set(feature_names_3)

    def test_feature_index_preserved(
        self, three_feature_idata: az.InferenceData, feature_names_3: list[str]
    ):
        """Original feature index is preserved in ranked output."""
        relevance = extract_length_scales(three_feature_idata, feature_names_3)
        ranked = rank_features(relevance)

        for entry in ranked:
            assert "feature_index" in entry
            # Feature index should correspond to the original position
            original_idx = feature_names_3.index(entry["feature_name"])
            assert entry["feature_index"] == original_idx
