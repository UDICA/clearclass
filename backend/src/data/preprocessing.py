"""Data preprocessing for GP binary classification.

Handles feature standardization and stratified train/test splitting.
Standardization is critical for GP kernels — the RBF kernel's length-scale
parameters are interpretable only when features are on a common scale.
"""

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class TrainTestSplit(BaseModel):
    """Stratified train/test split result.

    Attributes:
        X_train: Standardized training features.
        X_test: Standardized test features (using training scaler).
        y_train: Training target values.
        y_test: Test target values.
        train_indices: Original row indices assigned to the training set.
        test_indices: Original row indices assigned to the test set.
    """

    model_config = {"arbitrary_types_allowed": True}

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    test_indices: np.ndarray


class PreprocessedData(BaseModel):
    """Complete preprocessing result, ready for model fitting.

    Attributes:
        split: The train/test split with standardized features.
        scaler: Fitted StandardScaler (for transforming new observations at prediction time).
        feature_columns: Names of the feature columns, in order.
        target_column: Name of the target column.
    """

    model_config = {"arbitrary_types_allowed": True}

    split: TrainTestSplit
    scaler: StandardScaler
    feature_columns: list[str]
    target_column: str


def standardize_features(
    X: pd.DataFrame | np.ndarray,
    scaler: StandardScaler | None = None,
) -> tuple[np.ndarray, StandardScaler]:
    """Standardize features to zero mean and unit variance.

    If no scaler is provided, fits a new one on the input data. If a scaler
    is provided (e.g., one fitted on training data), uses it to transform
    the input without re-fitting.

    Args:
        X: Feature matrix (DataFrame or ndarray).
        scaler: Pre-fitted scaler to use. If None, fits a new one.

    Returns:
        Tuple of (standardized features as ndarray, fitted scaler).
    """
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    return X_scaled, scaler


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float,
    random_state: int,
) -> TrainTestSplit:
    """Split data into stratified train and test sets.

    Stratification ensures both sets have similar class proportions,
    which is important for binary classification with potentially
    imbalanced classes.

    Args:
        X: Feature matrix.
        y: Binary target vector.
        train_ratio: Fraction of data to use for training (0 < ratio < 1).
        random_state: Random seed for reproducibility.

    Returns:
        TrainTestSplit with features, targets, and original indices.

    Raises:
        ValueError: If train_ratio is not in (0, 1).
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(
            f"train_ratio must be between 0 and 1 (exclusive), got {train_ratio}."
        )
    indices = np.arange(len(y))
    test_size = 1.0 - train_ratio

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return TrainTestSplit(
        X_train=X[train_idx],
        X_test=X[test_idx],
        y_train=y[train_idx],
        y_test=y[test_idx],
        train_indices=train_idx,
        test_indices=test_idx,
    )


def preprocess(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    train_ratio: float,
    random_state: int = 42,
) -> PreprocessedData:
    """Full preprocessing pipeline: extract features, split, standardize.

    The pipeline order matters: split first, then standardize using only
    training data. This prevents information leakage from the test set
    into the standardization parameters.

    Args:
        df: Input DataFrame with features and target.
        target_column: Name of the binary target column.
        feature_columns: Names of the numeric feature columns to use.
        train_ratio: Fraction of data for training (0 < ratio < 1).
        random_state: Random seed for reproducibility.

    Returns:
        PreprocessedData with standardized train/test splits and the fitted scaler.
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(
            f"train_ratio must be between 0 and 1 (exclusive), got {train_ratio}."
        )

    X = df[feature_columns].values
    y = df[target_column].values

    # Split first to avoid data leakage in standardization
    raw_split = split_data(X, y, train_ratio=train_ratio, random_state=random_state)

    # Standardize: fit on training data only, transform both
    X_train_scaled, scaler = standardize_features(raw_split.X_train)
    X_test_scaled, _ = standardize_features(raw_split.X_test, scaler=scaler)

    split = TrainTestSplit(
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=raw_split.y_train,
        y_test=raw_split.y_test,
        train_indices=raw_split.train_indices,
        test_indices=raw_split.test_indices,
    )

    return PreprocessedData(
        split=split,
        scaler=scaler,
        feature_columns=feature_columns,
        target_column=target_column,
    )
