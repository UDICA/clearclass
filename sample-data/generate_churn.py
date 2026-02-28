#!/usr/bin/env python3
"""Generate a synthetic customer churn dataset with non-linear patterns.

The generated data is designed for demonstrating Bayesian GP classification.
Non-linear relationships between features and churn ensure that a GP model
captures patterns a linear classifier would miss. Deliberately sparse regions
in feature space produce high-uncertainty predictions, making the uncertainty
story visible in the demo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate a synthetic customer churn dataset with non-linear patterns "
            "and data-sparse regions, suitable for demonstrating Bayesian GP "
            "classification with uncertainty quantification."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--n-rows",
        type=int,
        default=800,
        help="Number of rows (customers) to generate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="churn_demo.csv",
        help="Output CSV filename (written to the same directory as this script).",
    )
    parser.add_argument(
        "--churn-rate",
        type=float,
        default=0.30,
        help="Approximate target churn rate (proportion of churned=1).",
    )
    return parser.parse_args(argv)


def _generate_features(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Generate the six numerical feature columns.

    Feature distributions are shaped to create realistic correlations and
    data-sparse regions that a GP will find uncertain.
    """
    # --- tenure_months ---
    # Bimodal: ~40%% are new customers (0-12 months), ~60%% established (12-60).
    # This gives the U-shaped churn curve something to work with.
    new_fraction = 0.40
    n_new = int(n * new_fraction)
    n_est = n - n_new
    tenure_new = rng.exponential(scale=4.0, size=n_new).clip(0.5, 12)
    tenure_est = rng.normal(loc=30, scale=12, size=n_est).clip(12, 72)
    tenure = np.concatenate([tenure_new, tenure_est])
    rng.shuffle(tenure)
    tenure = np.round(tenure, 1)

    # --- monthly_spend ---
    # Log-normal-ish, most between 20-150, some outliers up to 300.
    monthly_spend = rng.lognormal(mean=4.0, sigma=0.5, size=n).clip(15, 350)
    monthly_spend = np.round(monthly_spend, 2)

    # --- support_tickets ---
    # Poisson-distributed. Most customers file 0-3, a few file 8+.
    support_tickets = rng.poisson(lam=1.8, size=n).clip(0, 15)

    # --- usage_frequency ---
    # Sessions per month. Right-skewed: most are moderate, some are power users.
    usage_frequency = rng.gamma(shape=3.0, scale=5.0, size=n).clip(1, 60)
    usage_frequency = np.round(usage_frequency, 1)

    # --- satisfaction_score ---
    # 1-10 scale, slightly left-skewed (most are reasonably happy).
    satisfaction_score = rng.beta(a=5, b=2, size=n) * 9 + 1  # maps [0,1] -> [1,10]
    satisfaction_score = np.round(satisfaction_score, 1)

    # --- days_since_last_activity ---
    # Exponential with long tail. Most are recent, some dormant.
    days_since = rng.exponential(scale=12, size=n).clip(0, 120)
    days_since = np.round(days_since, 0).astype(int)

    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_spend": monthly_spend,
            "support_tickets": support_tickets,
            "usage_frequency": usage_frequency,
            "satisfaction_score": satisfaction_score,
            "days_since_last_activity": days_since,
        }
    )


def _compute_churn_probability(
    df: pd.DataFrame,
    target_rate: float,
) -> np.ndarray:
    """Compute latent churn probability from features via non-linear function.

    The logit of churn probability is built from additive non-linear
    components.  An intercept term is calibrated so the marginal churn rate
    approximately matches ``target_rate``.

    Key non-linearities:
    - Tenure: U-shaped (high churn for <6mo and >48mo, low in between).
    - Monthly spend: diminishing protective effect above ~$100.
    - Support tickets: roughly linear, slight concavity.
    - Usage frequency: strong protective effect, saturating.
    - Satisfaction score: strong protective effect, steeper at low end.
    - Days since last activity: increasing risk, concave.
    """
    tenure = df["tenure_months"].values
    spend = df["monthly_spend"].values
    tickets = df["support_tickets"].values
    usage = df["usage_frequency"].values
    satisfaction = df["satisfaction_score"].values
    days_since = df["days_since_last_activity"].values

    # --- Standardize each feature to roughly unit scale for mixing ---
    # (The GP will do its own standardization, but we need comparable
    # magnitudes here to combine effects.)

    # Tenure: U-curve centered at 24 months.
    # Quadratic in (tenure - 24), so both extremes increase churn risk.
    tenure_centered = (tenure - 24) / 12  # center, scale
    f_tenure = 0.5 * tenure_centered**2 - 0.8  # U-shape, min at 24

    # Spend: log-transform captures diminishing returns.
    f_spend = -0.7 * np.log(spend / 50)  # protective; diminishing above 50

    # Tickets: sqrt for slight concavity (many tickets saturates).
    f_tickets = 0.6 * np.sqrt(tickets)

    # Usage: log-based saturation.
    f_usage = -0.8 * np.log1p(usage / 5)  # protective, saturating

    # Satisfaction: logistic-ish steep drop for low scores.
    # Remap 1-10 -> standardized, apply tanh for nonlinearity.
    sat_std = (satisfaction - 5.5) / 2.5
    f_satisfaction = -1.0 * np.tanh(sat_std)  # protective for high scores

    # Days since: concave increasing risk.
    f_days = 0.4 * np.sqrt(days_since / 10)

    # Combine into latent logit.
    logit_p = f_tenure + f_spend + f_tickets + f_usage + f_satisfaction + f_days

    # Calibrate intercept so mean(sigmoid(logit_p + intercept)) ~ target_rate.
    # Simple grid search — fast enough for hundreds of rows.
    best_intercept = 0.0
    best_err = float("inf")
    for candidate in np.linspace(-5, 5, 2001):
        mean_p = np.mean(1.0 / (1.0 + np.exp(-(logit_p + candidate))))
        err = abs(mean_p - target_rate)
        if err < best_err:
            best_err = err
            best_intercept = candidate

    logit_p += best_intercept
    prob = 1.0 / (1.0 + np.exp(-logit_p))
    return prob


def _create_sparse_regions(
    rng: np.random.Generator,
    df: pd.DataFrame,
    prob: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Thin out observations in specific feature-space corners.

    This makes certain regions data-sparse so a GP fitted to this data will
    naturally produce wider credible intervals there.  We suppress (remove)
    some observations that fall into "unusual" combinations, then
    back-fill with random copies from dense regions to maintain the
    requested row count.

    Sparse corners:
    1. High tenure + high tickets + high satisfaction  (loyal but frustrated?)
    2. Low spend + high usage  (heavy free-tier users)
    """
    n = len(df)
    keep_mask = np.ones(n, dtype=bool)

    # Corner 1: tenure > 48 AND tickets >= 5 AND satisfaction > 7
    corner1 = (
        (df["tenure_months"] > 48)
        & (df["support_tickets"] >= 5)
        & (df["satisfaction_score"] > 7)
    )
    # Remove ~70% of observations in this corner.
    corner1_idx = np.where(corner1)[0]
    if len(corner1_idx) > 1:
        drop1 = rng.choice(corner1_idx, size=int(0.7 * len(corner1_idx)), replace=False)
        keep_mask[drop1] = False

    # Corner 2: spend < 30 AND usage > 25
    corner2 = (df["monthly_spend"] < 30) & (df["usage_frequency"] > 25)
    corner2_idx = np.where(corner2)[0]
    if len(corner2_idx) > 1:
        drop2 = rng.choice(
            corner2_idx, size=int(0.7 * len(corner2_idx)), replace=False
        )
        keep_mask[drop2] = False

    df_sparse = df.loc[keep_mask].reset_index(drop=True)
    prob_sparse = prob[keep_mask]

    # Back-fill to original count by duplicating from dense regions.
    n_missing = n - len(df_sparse)
    if n_missing > 0:
        dense_idx = rng.choice(len(df_sparse), size=n_missing, replace=True)
        df_fill = df_sparse.iloc[dense_idx].reset_index(drop=True)
        prob_fill = prob_sparse[dense_idx]

        # Add small jitter so duplicates are not exact copies.
        for col in df_fill.columns:
            std = df_sparse[col].std()
            jitter = rng.normal(0, std * 0.02, size=n_missing)
            df_fill[col] = df_fill[col] + jitter

        df_sparse = pd.concat([df_sparse, df_fill], ignore_index=True)
        prob_sparse = np.concatenate([prob_sparse, prob_fill])

    return df_sparse, prob_sparse


def _clip_features(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce sensible physical bounds after jittering."""
    df["tenure_months"] = df["tenure_months"].clip(lower=0.5).round(1)
    df["monthly_spend"] = df["monthly_spend"].clip(lower=10).round(2)
    df["support_tickets"] = df["support_tickets"].clip(lower=0).round(0).astype(int)
    df["usage_frequency"] = df["usage_frequency"].clip(lower=0.5).round(1)
    df["satisfaction_score"] = df["satisfaction_score"].clip(1, 10).round(1)
    df["days_since_last_activity"] = (
        df["days_since_last_activity"].clip(lower=0).round(0).astype(int)
    )
    return df


def generate(
    n_rows: int = 800,
    seed: int = 42,
    churn_rate: float = 0.30,
) -> pd.DataFrame:
    """Generate the synthetic churn dataset.

    Args:
        n_rows: Number of rows to generate.
        seed: Random seed.
        churn_rate: Approximate target churn rate.

    Returns:
        DataFrame with 6 feature columns and a ``churned`` target column.
    """
    rng = np.random.default_rng(seed)

    df = _generate_features(rng, n_rows)
    prob = _compute_churn_probability(df, target_rate=churn_rate)
    df, prob = _create_sparse_regions(rng, df, prob)
    df = _clip_features(df)

    # Sample binary labels from the calibrated probabilities.
    df["churned"] = rng.binomial(1, prob.clip(0.01, 0.99))

    return df


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI usage."""
    args = parse_args(argv)

    if args.n_rows < 10:
        print("Error: --n-rows must be at least 10.", file=sys.stderr)
        return 1
    if not 0 < args.churn_rate < 1:
        print("Error: --churn-rate must be between 0 and 1 (exclusive).", file=sys.stderr)
        return 1

    df = generate(n_rows=args.n_rows, seed=args.seed, churn_rate=args.churn_rate)

    # Write output relative to the script's directory.
    out_path = Path(__file__).resolve().parent / args.output
    df.to_csv(out_path, index=False)

    # Summary to stderr so stdout stays clean for piping.
    actual_rate = df["churned"].mean()
    print(f"Generated {len(df)} rows -> {out_path}", file=sys.stderr)
    print(f"Churn rate: {actual_rate:.3f} (target: {args.churn_rate:.3f})", file=sys.stderr)
    print(f"Features: {[c for c in df.columns if c != 'churned']}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
