"""Standalone feature relevance extraction from ARD length-scales.

In a GP classifier with an ARD (Automatic Relevance Determination) kernel,
each feature gets its own length-scale parameter. Shorter length-scales mean
the function varies more rapidly along that dimension, indicating the
feature is more informative for the classification. This module extracts
those posteriors and ranks features by relevance.

Designed to be called from the API layer without requiring a classifier
instance — useful for inspecting stored ArviZ InferenceData.
"""

import numpy as np
import arviz as az
from pydantic import BaseModel


class LengthScaleStats(BaseModel):
    """Posterior summary for a single feature's ARD length-scale.

    Attributes:
        feature_index: Position of this feature in the original data matrix.
        feature_name: Human-readable name for this feature.
        mean: Posterior mean of the length-scale.
        median: Posterior median of the length-scale.
        ci_95_lower: Lower bound of the 95% credible interval.
        ci_95_upper: Upper bound of the 95% credible interval.
        samples: Full posterior samples for this length-scale.
    """

    feature_index: int
    feature_name: str
    mean: float
    median: float
    ci_95_lower: float
    ci_95_upper: float
    samples: list[float]


class FeatureRelevance(BaseModel):
    """Feature relevance summary from ARD length-scale posteriors.

    Attributes:
        features: Per-feature length-scale posterior summaries, in the
            same order as the original feature columns.
    """

    features: list[LengthScaleStats]


def extract_length_scales(
    idata: az.InferenceData,
    feature_names: list[str],
) -> FeatureRelevance:
    """Extract per-feature ARD length-scale posteriors from InferenceData.

    Reads the ``rho`` parameter from the posterior group of the
    InferenceData object. Each element of the rho vector corresponds
    to one feature's length-scale. Returns summary statistics and
    raw posterior samples for each feature.

    Args:
        idata: ArviZ InferenceData with a ``posterior`` group containing
            a ``rho`` variable of shape (chain, draw, n_features).
        feature_names: List of feature names, one per dimension of rho.
            Must have the same length as the last dimension of rho.

    Returns:
        FeatureRelevance model with per-feature posterior summaries.

    Raises:
        KeyError: If ``rho`` is not found in the posterior group.
        ValueError: If the number of feature names doesn't match
            the number of rho dimensions.
    """
    rho = idata.posterior["rho"].values  # (n_chains, n_draws, n_features)

    # Flatten chains: (n_chains * n_draws, n_features)
    n_chains, n_draws = rho.shape[0], rho.shape[1]
    n_features = rho.shape[2] if rho.ndim == 3 else 1

    if len(feature_names) != n_features:
        raise ValueError(
            f"Expected {n_features} feature names but got {len(feature_names)}"
        )

    # Reshape to (total_draws, n_features)
    rho_flat = rho.reshape(n_chains * n_draws, n_features)

    features = []
    for d in range(n_features):
        samples_d = rho_flat[:, d]
        features.append(
            LengthScaleStats(
                feature_index=d,
                feature_name=feature_names[d],
                mean=float(np.mean(samples_d)),
                median=float(np.median(samples_d)),
                ci_95_lower=float(np.percentile(samples_d, 2.5)),
                ci_95_upper=float(np.percentile(samples_d, 97.5)),
                samples=samples_d.tolist(),
            )
        )

    return FeatureRelevance(features=features)


def rank_features(relevance: FeatureRelevance) -> list[dict]:
    """Rank features by relevance (shorter length-scale = more relevant).

    Sorts features by median length-scale in ascending order. The feature
    with the shortest median length-scale ranks first (most relevant),
    because a shorter length-scale means the GP function varies more
    rapidly along that feature — it's more informative.

    Args:
        relevance: FeatureRelevance model from extract_length_scales.

    Returns:
        List of dicts sorted by relevance (most relevant first), each
        containing ``rank`` (1-indexed), ``feature_name``,
        ``feature_index``, and ``median_length_scale``.
    """
    # Sort by median length-scale ascending
    sorted_features = sorted(relevance.features, key=lambda f: f.median)

    ranked = []
    for i, feature in enumerate(sorted_features):
        ranked.append({
            "rank": i + 1,
            "feature_name": feature.feature_name,
            "feature_index": feature.feature_index,
            "median_length_scale": feature.median,
        })

    return ranked
