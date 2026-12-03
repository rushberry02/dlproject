"""Shared feature schema and leakage-safe original/augmented data loading."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
NUMERIC = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
           "HasCrCard", "IsActiveMember", "EstimatedSalary"]
CATEGORICAL = ["Geography", "Gender"]
FEATURES = NUMERIC + CATEGORICAL
PROVENANCE = ["DatasetSplit", "IsSynthetic", "SourceRowIndex", "NeighborRowIndex"]


def make_preprocessor():
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def load_data(path):
    data = pd.read_csv(path)
    missing = sorted(set(FEATURES + ["Exited"]) - set(data.columns))
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    columns = FEATURES + ["Exited"] + [c for c in PROVENANCE if c in data.columns]
    data = data[columns].copy()
    if data.isna().any().any():
        raise ValueError("The dataset requires complete rows; missing values found.")
    if set(data["Exited"].unique()) != {0, 1}:
        raise ValueError("Exited must contain both binary classes, 0 and 1.")
    if not np.isfinite(data[NUMERIC].to_numpy(dtype=float)).all():
        raise ValueError("Numeric features must contain finite values.")
    return data.drop(columns="Exited"), data["Exited"].astype(int)


def split_data(X, y, seed):
    """Use fixed audited partitions when present; otherwise stratify 60/20/20."""
    if not X.index.equals(y.index):
        raise ValueError("Feature and target row indices must match.")
    if "IsSynthetic" in X:
        if not X.IsSynthetic.isin([0, 1]).all():
            raise ValueError("IsSynthetic must be 0 or 1.")
        if X.IsSynthetic.any() and "DatasetSplit" not in X:
            raise ValueError("Synthetic rows require fixed DatasetSplit metadata.")
    if "DatasetSplit" in X:
        if not set(PROVENANCE).issubset(X.columns):
            raise ValueError("Fixed partitions require all provenance columns.")
        if set(X.DatasetSplit.unique()) != {"train", "validation", "test"}:
            raise ValueError("DatasetSplit must contain train, validation, and test.")
        synthetic = X.IsSynthetic.eq(1)
        if (synthetic & X.DatasetSplit.ne("train")).any():
            raise ValueError("Synthetic rows are allowed only in training.")
        original_train = X.loc[~synthetic & X.DatasetSplit.eq("train"), "SourceRowIndex"]
        originals = X.loc[~synthetic, "SourceRowIndex"]
        if originals.duplicated().any():
            raise ValueError("Original source rows must be unique across partitions.")
        for column in ["SourceRowIndex", "NeighborRowIndex"]:
            if not X.loc[synthetic, column].isin(original_train).all():
                raise ValueError("Synthetic donors must belong to original training rows.")
        parts = [X.DatasetSplit.eq(name) for name in ["train", "validation", "test"]]
        if any(y.loc[mask].nunique() != 2 for mask in parts):
            raise ValueError("Every partition must contain both target classes.")
        return (*[X.loc[mask, FEATURES].copy() for mask in parts],
                *[y.loc[mask].copy() for mask in parts])
    X = X[FEATURES]
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
