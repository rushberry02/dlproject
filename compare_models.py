"""Reproducible churn model comparison. Run with --help for options."""

import argparse
import json
import os
from pathlib import Path
import platform
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, average_precision_score, accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve, precision_recall_curve,
)
import tensorflow as tf
import xgboost
from xgboost import XGBClassifier

from data_pipeline import ROOT, NUMERIC, CATEGORICAL, FEATURES, make_preprocessor, load_data, split_data


def evaluate(y, probabilities, threshold):
    probabilities = np.asarray(probabilities).reshape(-1)
    if len(probabilities) != len(y) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid model probabilities.")
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def save_plots(y_test, predictions, history, output, threshold):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, probabilities in predictions.items():
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_test, probabilities):.3f})")
        precision, recall, _ = precision_recall_curve(y_test, probabilities)
        axes[1].plot(recall, precision, label=f"{name} ({average_precision_score(y_test, probabilities):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Test ROC curves (AUC)")
    axes[1].axhline(float(y_test.mean()), color="k", linestyle="--", alpha=0.4)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Test precision-recall curves (AP)")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "test_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (name, probabilities) in zip(axes.flat, predictions.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, probabilities >= threshold, labels=[0, 1],
            display_labels=["Stayed", "Churned"], ax=ax, colorbar=False,
        )
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["loss"], label="Training")
    ax.plot(history["val_loss"], label="Validation")
    ax.set(xlabel="Epoch (zero-based)", ylabel="Binary cross-entropy", title="ANN learning curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "ann_learning_curve.png", dpi=150)
    plt.close(fig)


def run_comparison(data_path=ROOT / "Churn_Modelling.csv",
                   output_dir=ROOT / "comparison_results", epochs=50,
                   seed=42, threshold=0.5):
    if epochs < 1 or not 0 < threshold < 1:
        raise ValueError("Epochs must be positive and threshold must be between 0 and 1.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    X, y = load_data(data_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed)
    preprocessor = make_preprocessor()
    # Fit all preprocessing exclusively on the training partition.
    train = preprocessor.fit_transform(X_train).astype(np.float32)
    val = preprocessor.transform(X_val).astype(np.float32)
    test = preprocessor.transform(X_test).astype(np.float32)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                 n_jobs=-1, random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                 eval_metric="logloss", n_jobs=4, random_state=seed),
        "ANN": tf.keras.Sequential([
            tf.keras.layers.Input(shape=(train.shape[1],)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]),
    }
    validation_rows, test_rows, probabilities, history = [], [], {}, {}
    for name, model in models.items():
        print(f"Training {name}...", flush=True)
        start = time.perf_counter()
        if name == "ANN":
            model.compile(optimizer="adam", loss="binary_crossentropy")
            fitted = model.fit(
                train, y_train.to_numpy(), validation_data=(val, y_val.to_numpy()),
                epochs=epochs, batch_size=32, verbose=0,
                callbacks=[tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=8, restore_best_weights=True)],
            )
            history = {k: [float(v) for v in values] for k, values in fitted.history.items()}
            val_prob = model.predict(val, verbose=0).ravel()
        else:
            model.fit(train, y_train)
            val_prob = model.predict_proba(val)[:, 1]
        duration = time.perf_counter() - start
        validation_rows.append({"model": name, **evaluate(y_val, val_prob, threshold),
                                "fit_and_validation_seconds": duration})

    # Select using validation AUC before inspecting any test results.
    validation = pd.DataFrame(validation_rows).sort_values("roc_auc", ascending=False)
    selected = str(validation.iloc[0]["model"])
    for name, model in models.items():
        probabilities[name] = (model.predict(test, verbose=0).ravel() if name == "ANN"
                               else model.predict_proba(test)[:, 1])
        test_rows.append({"model": name, **evaluate(y_test, probabilities[name], threshold)})
    results = pd.DataFrame(test_rows)
    validation.to_csv(output / "validation_metrics.csv", index=False)
    results.to_csv(output / "test_metrics.csv", index=False)
    prediction_table = pd.DataFrame({"source_row_index": X_test.index, "actual_churn": y_test.to_numpy()})
    for name, prob in probabilities.items():
        prediction_table[f"{name}_probability"] = prob
    prediction_table.to_csv(output / "test_predictions.csv", index=False)
    joblib.dump(preprocessor, output / "preprocessor.joblib")
    for name, model in models.items():
        stem = name.lower().replace(" ", "_")
        if name == "ANN":
            model.save(output / "ann.keras")
        elif name == "XGBoost":
            model.save_model(output / "xgboost.json")
        else:
            joblib.dump(model, output / f"{stem}.joblib")
    metadata = {
        "selected_model": selected, "selection_metric": "validation ROC-AUC",
        "threshold": threshold, "seed": seed, "max_ann_epochs": epochs,
        "actual_ann_epochs": len(history["loss"]), "features": FEATURES,
        "data_path": str(Path(data_path).resolve()),
        "splits": {name: {"rows": len(target), "churn_rate": float(target.mean()),
                          "row_indices": target.index.tolist()}
                   for name, target in [("train", y_train), ("validation", y_val), ("test", y_test)]},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                     "tensorflow": tf.__version__, "xgboost": xgboost.__version__},
        "ann_history": history,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    save_plots(y_test, probabilities, history, output, threshold)
    print(f"\nSelected by validation ROC-AUC: {selected}")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nResults saved to {output.resolve()}")
    return validation, results, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "Churn_Modelling.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "comparison_results")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    run_comparison(args.data, args.output, args.epochs, args.seed, args.threshold)
