"""Create a labeled synthetic training expansion, preserving source holdouts."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.neighbors import NearestNeighbors
from data_pipeline import ROOT, FEATURES, NUMERIC, load_data, split_data

CONTINUOUS = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]
STRATA = ["Geography", "Gender", "NumOfProducts", "HasCrCard", "IsActiveMember", "Exited", "ZeroBalance"]


def audit_source(data):
    required = ["RowNumber", "CustomerId", "Surname"] + FEATURES + ["Exited"]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Missing source columns: {missing}")
    if data[required].isna().any().any():
        raise ValueError("Resolve missing source values before augmentation.")
    if data.CustomerId.duplicated().any() or data[FEATURES].duplicated().any():
        raise ValueError("Resolve duplicate customers/features before augmentation.")
    bounds = {"CreditScore": (350, 850), "Age": (18, 100), "Tenure": (0, 50),
              "Balance": (0, 1e9), "EstimatedSalary": (0, 1e9), "NumOfProducts": (1, 4)}
    for col, (low, high) in bounds.items():
        values = pd.to_numeric(data[col], errors="raise")
        if not np.isfinite(values).all() or not values.between(low, high).all():
            raise ValueError(f"Source values outside configured bounds: {col}")
    for col in ["CreditScore", "Age", "Tenure", "NumOfProducts"]:
        if not data[col].eq(data[col].round()).all():
            raise ValueError(f"Expected whole-number values: {col}")
    for col in ["HasCrCard", "IsActiveMember", "Exited"]:
        if not data[col].isin([0, 1]).all():
            raise ValueError(f"Expected binary values: {col}")
    return {"rows": len(data), "missing_cells": 0, "duplicate_customer_ids": 0,
            "duplicate_feature_rows": 0, "churn_rate": float(data.Exited.mean()),
            "note": "No source values were imputed, relabeled, or silently corrected."}


def synthesize(train, count, seed):
    """Smooth local source records within identical categorical/label strata."""
    rng = np.random.default_rng(seed)
    base = train.reset_index().rename(columns={"index": "SourceRowIndex"})
    values = base[CONTINUOUS].to_numpy(dtype=float)
    std = np.maximum(values.std(axis=0), 1e-8)
    z = (values - values.mean(axis=0)) / std
    base["ZeroBalance"] = base.Balance.eq(0)
    neighbors = np.zeros((len(base), 5), dtype=int)
    counts = np.ones(len(base), dtype=int)
    for positions in base.groupby(STRATA, observed=True).indices.values():
        if len(positions) == 1:
            neighbors[positions[0], :] = positions[0]
            continue
        k = min(6, len(positions))
        indices = NearestNeighbors(n_neighbors=k).fit(z[positions]).kneighbors(z[positions], return_distance=False)
        for row, local in enumerate(indices):
            candidates = positions[local[local != row]][:5]
            neighbors[positions[row], :len(candidates)] = candidates
            counts[positions[row]] = len(candidates)
    # Balanced repetition preserves empirical donor/category frequencies closely.
    anchors = np.tile(np.arange(len(base)), count // len(base))
    remainder = rng.choice(len(base), size=count % len(base), replace=False)
    anchors = np.concatenate([anchors, remainder])
    rng.shuffle(anchors)
    partners = neighbors[anchors, (rng.random(count) * counts[anchors]).astype(int)]
    alpha = rng.uniform(0.05, 0.25, size=(count, 1))
    noise_scale = std * np.array([0.06, 0.07, 0.10, 0.035, 0.04])
    generated = values[anchors] + alpha * (values[partners] - values[anchors])
    generated += rng.normal(size=generated.shape) * noise_scale
    generated = np.clip(generated, values.min(axis=0), values.max(axis=0))
    result = base.iloc[anchors][FEATURES + ["Exited"]].reset_index(drop=True).copy()
    for i, col in enumerate(CONTINUOUS):
        result[col] = generated[:, i]
    for col in ["CreditScore", "Age", "Tenure"]:
        result[col] = result[col].round().astype(int)
    for col in ["Balance", "EstimatedSalary"]:
        result[col] = result[col].round(2)
    zero = base.iloc[anchors].Balance.to_numpy() == 0
    result.loc[zero, "Balance"] = 0.0
    result.loc[~zero, "Balance"] = result.loc[~zero, "Balance"].clip(lower=0.01)
    result["SourceRowIndex"] = base.iloc[anchors].SourceRowIndex.to_numpy()
    result["NeighborRowIndex"] = base.iloc[partners].SourceRowIndex.to_numpy()
    # Do not silently accept repeated records masquerading as additional samples.
    hashes = pd.util.hash_pandas_object(result[FEATURES], index=False)
    original_hashes = pd.util.hash_pandas_object(train[FEATURES], index=False)
    if hashes.duplicated().any() or hashes.isin(original_hashes).any():
        raise RuntimeError("Duplicate generated features found; retry with a different seed.")
    return result


def quality_report(train, synthetic, output):
    numeric = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.flat, CONTINUOUS):
        a, b = train[col], synthetic[col]
        numeric[col] = {"source_train_mean": float(a.mean()), "synthetic_mean": float(b.mean()),
                        "source_train_std": float(a.std()), "synthetic_std": float(b.std()),
                        "ks_distance": float(ks_2samp(a, b).statistic),
                        "mean_shift_in_source_std": float(abs(a.mean() - b.mean()) / max(a.std(), 1e-8))}
        bins = np.linspace(a.min(), a.max(), 31)
        ax.hist(a, bins=bins, density=True, histtype="step", label="Source training", linewidth=1.5)
        ax.hist(b, bins=bins, density=True, histtype="step", label="Synthetic training", linewidth=1.5)
        ax.set_title(col)
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Training-data distribution checks (not evidence of real-world validity)")
    fig.tight_layout()
    fig.savefig(output / "distribution_checks.png", dpi=150)
    plt.close(fig)
    categorical = {}
    for col in STRATA[:-1]:
        a = train[col].value_counts(normalize=True)
        b = synthetic[col].value_counts(normalize=True).reindex(a.index, fill_value=0)
        categorical[col] = {"total_variation_distance": float(abs(a - b).sum() / 2),
                            "source_train": {str(k): float(v) for k, v in a.items()},
                            "synthetic": {str(k): float(v) for k, v in b.items()}}
    corr_cols = NUMERIC + ["Exited"]
    delta = synthetic[corr_cols].corr() - train[corr_cols].corr()
    delta.to_csv(output / "correlation_drift.csv")
    return {"numeric": numeric, "categorical": categorical,
            "max_absolute_numeric_correlation_drift": float(delta.abs().to_numpy().max()),
            "zero_balance_rate": {"source_train": float(train.Balance.eq(0).mean()),
                                  "synthetic": float(synthetic.Balance.eq(0).mean())},
            "limitations": ["Synthetic rows are variations of the source training population, not new observations.",
                            "Labels are inherited from same-class donors, not measured customer outcomes.",
                            "Source biases and omissions remain; no new countries, time trends, or behavioral evidence are added.",
                            "Distribution similarity does not prove realism, privacy, or improved predictive performance."]}


def expand_dataset(data_path=ROOT / "Churn_Modelling.csv", output_dir=ROOT / "data" / "expanded",
                   total_rows=100000, seed=42):
    source = pd.read_csv(data_path)
    audit = audit_source(source)
    if total_rows <= len(source):
        raise ValueError("Total rows must exceed the number of source records.")
    if "IsSynthetic" in source or "DatasetSplit" in source:
        raise ValueError("Start from the original source CSV, not an augmented dataset.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    X, y = load_data(data_path)
    X_train, X_val, X_test, *_ = split_data(X, y, seed)
    train = source.loc[X_train.index].copy()
    print(f"Generating {total_rows - len(source):,} synthetic rows from {len(train):,} training records...", flush=True)
    synthetic = synthesize(train, total_rows - len(source), seed)
    synthetic["RowNumber"] = np.arange(int(source.RowNumber.max()) + 1, int(source.RowNumber.max()) + 1 + len(synthetic))
    synthetic["CustomerId"] = np.arange(int(source.CustomerId.max()) + 1, int(source.CustomerId.max()) + 1 + len(synthetic))
    synthetic["Surname"] = [f"SYNTHETIC_{i:06d}" for i in range(1, len(synthetic) + 1)]
    synthetic["IsSynthetic"] = 1
    synthetic["DatasetSplit"] = "train"
    original = source.copy()
    original["IsSynthetic"] = 0
    original["DatasetSplit"] = "train"
    original.loc[X_val.index, "DatasetSplit"] = "validation"
    original.loc[X_test.index, "DatasetSplit"] = "test"
    original["SourceRowIndex"] = original.index
    original["NeighborRowIndex"] = original.index
    combined = pd.concat([original, synthetic[original.columns]], ignore_index=True)
    if combined[FEATURES].duplicated().any() or combined.CustomerId.duplicated().any():
        raise RuntimeError("Expanded dataset contains duplicate features or customer IDs.")
    # Guard integration before writing output.
    split_data(combined[FEATURES + ["DatasetSplit", "IsSynthetic", "SourceRowIndex", "NeighborRowIndex"]], combined.Exited, seed)
    dataset_path = output / "Churn_Modelling_100k.csv" if total_rows == 100000 else output / f"Churn_Modelling_{total_rows}.csv"
    combined.to_csv(dataset_path, index=False)
    report = quality_report(train, synthetic, output)
    report.update({"source_audit": audit, "total_rows": len(combined), "synthetic_rows": len(synthetic),
                   "partitions": combined.DatasetSplit.value_counts().to_dict(),
                   "seed": seed, "source_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
                   "output_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
                   "method": "Same-category/same-label local-neighbor smoothing with bounded small numeric perturbations; zero balances preserved.",
                   "duplicate_feature_rows": 0, "duplicate_customer_ids": 0,
                   "label_policy": "Inherited from training donor; Exited is never a predictor.",
                   "provenance": "SourceRowIndex and NeighborRowIndex refer to zero-based original CSV rows; IDs and names for synthetic rows are placeholders."})
    (output / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {len(combined):,} rows to {dataset_path}")
    print(f"Partitions: {report['partitions']}")
    print(f"Maximum KS distance: {max(v['ks_distance'] for v in report['numeric'].values()):.4f}")
    print(f"Maximum correlation drift: {report['max_absolute_numeric_correlation_drift']:.4f}")
    return dataset_path, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "Churn_Modelling.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "expanded")
    parser.add_argument("--total-rows", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    expand_dataset(args.data, args.output, args.total_rows, args.seed)
