"""Export generation utilities.

Generates CSV and markdown content from model results. These functions
produce string content that the API serves as downloadable files.
"""

import csv
import io

from src.inference.diagnostics import DiagnosticsSummary
from src.inference.feature_relevance import FeatureRelevance, rank_features
from src.models.base import PredictionResult


def generate_csv_export(
    train_predictions: PredictionResult,
    test_predictions: PredictionResult,
    train_indices: list[int],
    test_indices: list[int],
    y_train: list[int],
    y_test: list[int],
) -> str:
    """Generate CSV content from per-observation predictions.

    Each row contains the observation index, split assignment, true label,
    posterior mean/median, credible intervals at 50/80/95% levels, and
    uncertainty flags.

    Args:
        train_predictions: Predictions for training observations.
        test_predictions: Predictions for test observations.
        train_indices: Original row indices for the training set.
        test_indices: Original row indices for the test set.
        y_train: True labels for training observations.
        y_test: True labels for test observations.

    Returns:
        CSV content as a string.
    """
    output = io.StringIO()
    writer = csv.writer(output)

    # Header
    writer.writerow([
        "index", "split", "true_label",
        "posterior_mean", "posterior_median",
        "ci_50_lower", "ci_50_upper",
        "ci_80_lower", "ci_80_upper",
        "ci_95_lower", "ci_95_upper",
        "high_uncertainty", "boundary_straddle",
    ])

    # Training observations
    _write_prediction_rows(
        writer, train_predictions, train_indices, y_train, "train"
    )

    # Test observations
    _write_prediction_rows(
        writer, test_predictions, test_indices, y_test, "test"
    )

    return output.getvalue()


def generate_markdown_export(
    method: str,
    diagnostics: DiagnosticsSummary,
    feature_relevance: FeatureRelevance,
    train_predictions: PredictionResult,
    test_predictions: PredictionResult,
    fit_time_seconds: float,
    n_chains: int,
    n_samples_per_chain: int,
) -> str:
    """Generate a markdown model summary.

    Includes the method used, MCMC configuration and diagnostics,
    feature relevance ranking, and high-level prediction statistics.

    Args:
        method: Model method (full/hsgp/comparison).
        diagnostics: MCMC diagnostics summary.
        feature_relevance: ARD length-scale posteriors.
        train_predictions: Training set predictions.
        test_predictions: Test set predictions.
        fit_time_seconds: Wall-clock MCMC fitting time.
        n_chains: Number of MCMC chains.
        n_samples_per_chain: Post-warmup draws per chain.

    Returns:
        Markdown content as a string.
    """
    lines: list[str] = []

    # Title
    lines.append("# Model Summary")
    lines.append("")

    # Method and config
    lines.append("## Configuration")
    lines.append("")
    lines.append(f"- **Method**: {method}")
    lines.append(f"- **Chains**: {n_chains}")
    lines.append(f"- **Samples per chain**: {n_samples_per_chain}")
    lines.append(f"- **Fit time**: {fit_time_seconds:.1f} seconds")
    lines.append("")

    # Diagnostics
    lines.append("## MCMC Diagnostics")
    lines.append("")
    lines.append(f"- **Divergences**: {diagnostics.n_divergences}")

    if diagnostics.warnings:
        lines.append("")
        lines.append("### Warnings")
        lines.append("")
        for warning in diagnostics.warnings:
            lines.append(f"- {warning}")
    else:
        lines.append("- All diagnostics healthy")
    lines.append("")

    # Rhat table
    lines.append("### Convergence (Rhat)")
    lines.append("")
    lines.append("| Parameter | Rhat |")
    lines.append("|-----------|------|")
    for param, value in sorted(diagnostics.rhat.items()):
        lines.append(f"| {param} | {value:.4f} |")
    lines.append("")

    # Feature relevance
    lines.append("## Feature Relevance")
    lines.append("")
    lines.append("Ranked by median ARD length-scale (shorter = more relevant):")
    lines.append("")
    lines.append("| Rank | Feature | Median Length-Scale | 95% CI |")
    lines.append("|------|---------|---------------------|--------|")

    ranking = rank_features(feature_relevance)
    feat_map = {f.feature_index: f for f in feature_relevance.features}

    for r in ranking:
        feat = feat_map[r["feature_index"]]
        lines.append(
            f"| {r['rank']} | {r['feature_name']} | "
            f"{feat.median:.3f} | [{feat.ci_95_lower:.3f}, {feat.ci_95_upper:.3f}] |"
        )
    lines.append("")

    # Prediction statistics
    n_train = len(train_predictions.posterior_mean)
    n_test = len(test_predictions.posterior_mean)
    n_train_unc = sum(train_predictions.high_uncertainty_flags)
    n_test_unc = sum(test_predictions.high_uncertainty_flags)
    n_train_straddle = sum(train_predictions.boundary_straddle_flags)
    n_test_straddle = sum(test_predictions.boundary_straddle_flags)

    lines.append("## Prediction Summary")
    lines.append("")
    lines.append(f"- **Training observations**: {n_train}")
    lines.append(f"- **Test observations**: {n_test}")
    lines.append(
        f"- **High uncertainty (train)**: {n_train_unc} "
        f"({100 * n_train_unc / max(n_train, 1):.1f}%)"
    )
    lines.append(
        f"- **High uncertainty (test)**: {n_test_unc} "
        f"({100 * n_test_unc / max(n_test, 1):.1f}%)"
    )
    lines.append(
        f"- **Boundary straddle (train)**: {n_train_straddle} "
        f"({100 * n_train_straddle / max(n_train, 1):.1f}%)"
    )
    lines.append(
        f"- **Boundary straddle (test)**: {n_test_straddle} "
        f"({100 * n_test_straddle / max(n_test, 1):.1f}%)"
    )
    lines.append("")

    return "\n".join(lines)


def _write_prediction_rows(
    writer: csv.writer,
    predictions: PredictionResult,
    indices: list[int],
    y_values: list[int],
    split_label: str,
) -> None:
    """Write prediction rows to a CSV writer.

    Args:
        writer: CSV writer instance.
        predictions: PredictionResult from the classifier.
        indices: Original row indices.
        y_values: True labels.
        split_label: "train" or "test".
    """
    for i in range(len(predictions.posterior_mean)):
        idx = indices[i] if i < len(indices) else i
        label = y_values[i] if i < len(y_values) else ""

        writer.writerow([
            idx, split_label, label,
            f"{predictions.posterior_mean[i]:.6f}",
            f"{predictions.posterior_median[i]:.6f}",
            f"{predictions.ci_50_lower[i]:.6f}",
            f"{predictions.ci_50_upper[i]:.6f}",
            f"{predictions.ci_80_lower[i]:.6f}",
            f"{predictions.ci_80_upper[i]:.6f}",
            f"{predictions.ci_95_lower[i]:.6f}",
            f"{predictions.ci_95_upper[i]:.6f}",
            predictions.high_uncertainty_flags[i],
            predictions.boundary_straddle_flags[i],
        ])
