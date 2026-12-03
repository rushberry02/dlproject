"""Tune the churn ANN with Keras Tuner, Dropout, L2, and early stopping."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from compare_models import (
    ROOT, FEATURES, evaluate, load_data, make_preprocessor, split_data,
    joblib, np, pd, plt, tf, roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score, ConfusionMatrixDisplay,
)
import keras_tuner as kt


def build_ann(hp, input_dim):
    depth = hp.Int("hidden_layers", 1, 3)
    rate = hp.Choice("learning_rate", [0.0001, 0.0003, 0.001, 0.003])
    dropout = hp.Choice("dropout", [0.1, 0.2, 0.3, 0.4])
    strength = hp.Choice("l2", [0.000001, 0.00001, 0.0001, 0.001])
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(input_dim,))])
    for i in range(3):
        # Register conditional parameters so unused layers are not tuned.
        with hp.conditional_scope("hidden_layers", list(range(i + 1, 4))):
            units = hp.Int(f"units_{i + 1}", 32, 128, step=32)
        if i < depth:
            model.add(tf.keras.layers.Dense(
                units, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(strength)
            ))
            model.add(tf.keras.layers.Dropout(dropout))
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=rate),
        loss="binary_crossentropy", metrics=[tf.keras.metrics.AUC(name="auc")],
    )
    return model


def early_stopping(patience):
    # Same objective as tuner checkpoint selection; L2 also affects val_loss.
    return tf.keras.callbacks.EarlyStopping(
        monitor="val_auc", mode="max", patience=patience, restore_best_weights=True
    )


class RecordingRandomSearch(kt.RandomSearch):
    """Keep complete learning curves alongside the tuner's checkpoints."""

    def run_trial(self, trial, *args, **kwargs):
        print(f"Trial {trial.trial_id}: {trial.hyperparameters.values}", flush=True)
        histories = super().run_trial(trial, *args, **kwargs)
        history = {k: [float(v) for v in values]
                   for k, values in histories[0].history.items()}
        Path(self.get_trial_dir(trial.trial_id), "learning_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        print(f"  Best validation AUC: {max(history['val_auc']):.4f}; "
              f"epochs: {len(history['loss'])}", flush=True)
        return histories


def save_tuning_plots(histories, y_test, probabilities, output, threshold):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, (name, history) in enumerate(histories.items()):
        epochs = range(1, len(history["loss"]) + 1)
        for key, label in [("loss", "Train"), ("val_loss", "Validation")]:
            axes[row, 0].plot(epochs, history[key], label=label)
        for key, label in [("auc", "Train"), ("val_auc", "Validation")]:
            axes[row, 1].plot(epochs, history[key], label=label)
        axes[row, 0].set(title=f"{name}: loss (includes any L2 penalty)", ylabel="Loss")
        axes[row, 1].set(title=f"{name}: ROC-AUC", ylabel="Keras AUC")
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, prob in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_test, prob):.3f})")
        precision, recall, _ = precision_recall_curve(y_test, prob)
        axes[1].plot(recall, precision, label=f"{name} ({average_precision_score(y_test, prob):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].axhline(float(y_test.mean()), color="k", linestyle="--", alpha=0.4)
    axes[0].set(xlabel="False positive rate", ylabel="Recall", title="Test ROC curves (AUC)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Test precision-recall curves (AP)")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "test_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, prob) in zip(axes, probabilities.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, prob >= threshold, labels=[0, 1],
            display_labels=["Stayed", "Churned"], ax=ax, colorbar=False,
        )
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def run_tuning(data_path=ROOT / "Churn_Modelling.csv", output_dir=ROOT / "ann_tuning_results",
               max_trials=12, epochs=60, patience=8, seed=42, threshold=0.5):
    if min(max_trials, epochs, patience) < 1 or not 0 < threshold < 1:
        raise ValueError("Trials, epochs, patience must be positive; threshold must be between 0 and 1.")
    # A fresh directory per run preserves earlier search results and checkpoints.
    output = Path(output_dir) / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    X, y = load_data(data_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed)
    preprocessor = make_preprocessor()
    train = preprocessor.fit_transform(X_train).astype(np.float32)
    val = preprocessor.transform(X_val).astype(np.float32)
    # Test rows are transformed and evaluated only after tuning has finished.
    print("Training baseline ANN (64, 32; no Dropout or L2)...", flush=True)
    baseline = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(train.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    baseline.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                     loss="binary_crossentropy", metrics=[tf.keras.metrics.AUC(name="auc")])
    fitted = baseline.fit(
        train, y_train.to_numpy(), validation_data=(val, y_val.to_numpy()),
        epochs=epochs, batch_size=32, verbose=0, callbacks=[early_stopping(patience)],
    )
    baseline_history = {k: [float(v) for v in values] for k, values in fitted.history.items()}
    baseline.save(output / "baseline_ann.keras")
    # The tuner's random initialization is independent of baseline training duration.
    tf.keras.utils.set_random_seed(seed)
    tuner = RecordingRandomSearch(
        hypermodel=lambda hp: build_ann(hp, train.shape[1]),
        objective=kt.Objective("val_auc", direction="max"), max_trials=max_trials,
        seed=seed, directory=str(output / "search"), project_name="ann", overwrite=False,
        executions_per_trial=1,
    )
    tuner.search(
        train, y_train.to_numpy(), validation_data=(val, y_val.to_numpy()),
        epochs=epochs, batch_size=32, verbose=0, callbacks=[early_stopping(patience)],
    )
    # Load the best trial's best validation-AUC checkpoint, without a random refit.
    best_trial = tuner.oracle.get_best_trials(num_trials=1)[0]
    if best_trial.status != "COMPLETED":
        raise RuntimeError("No completed tuning trial. Inspect the saved search logs.")
    tuned = tuner.get_best_models(num_models=1)[0]
    tuned_history = json.loads(Path(tuner.get_trial_dir(best_trial.trial_id),
                                   "learning_history.json").read_text(encoding="utf-8"))
    models = {"Baseline ANN": baseline, "Tuned ANN": tuned}
    validation_rows = [
        {"model": name, **evaluate(y_val, model.predict(val, verbose=0).ravel(), threshold)}
        for name, model in models.items()
    ]
    validation = pd.DataFrame(validation_rows)
    selected = str(validation.sort_values("roc_auc", ascending=False).iloc[0]["model"])
    test = preprocessor.transform(X_test).astype(np.float32)
    probabilities = {name: model.predict(test, verbose=0).ravel() for name, model in models.items()}
    results = pd.DataFrame([
        {"model": name, **evaluate(y_test, prob, threshold)} for name, prob in probabilities.items()
    ])
    trial_rows = []
    for trial in tuner.oracle.trials.values():
        history_path = Path(tuner.get_trial_dir(trial.trial_id), "learning_history.json")
        trial_history = json.loads(history_path.read_text()) if history_path.exists() else {}
        trial_rows.append({"trial_id": trial.trial_id, "status": trial.status,
                           "best_validation_keras_auc": trial.score,
                           "epochs_trained": len(trial_history.get("loss", [])),
                           **trial.hyperparameters.values})
    trials = pd.DataFrame(trial_rows).sort_values("best_validation_keras_auc", ascending=False)
    trials.to_csv(output / "trials.csv", index=False)
    validation.to_csv(output / "validation_metrics.csv", index=False)
    results.to_csv(output / "test_metrics.csv", index=False)
    prediction_table = pd.DataFrame({"source_row_index": X_test.index,
                                     "actual_churn": y_test.to_numpy()})
    for name, prob in probabilities.items():
        prediction_table[f"{name}_probability"] = prob
    prediction_table.to_csv(output / "test_predictions.csv", index=False)
    tuned.save(output / "tuned_ann.keras")
    joblib.dump(preprocessor, output / "preprocessor.joblib")
    (output / "best_hyperparameters.json").write_text(
        json.dumps(best_trial.hyperparameters.values, indent=2), encoding="utf-8"
    )
    histories = {"Baseline ANN": baseline_history, "Tuned ANN": tuned_history}
    metadata = {
        "output_dir": str(output.resolve()), "seed": seed, "threshold": threshold,
        "max_trials": max_trials, "max_epochs": epochs, "patience": patience,
        "batch_size": 32, "best_trial_id": best_trial.trial_id,
        "tuner_objective": "validation Keras ROC-AUC (threshold approximation)",
        "best_trial_score": best_trial.score, "selected_model": selected,
        "selection_metric": "exact validation ROC-AUC between baseline and tuned ANN",
        "best_hyperparameters": best_trial.hyperparameters.values,
        "search_space": tuner.oracle.hyperparameters.get_config(),
        "early_stopping": {"monitor": "val_auc", "mode": "max", "restore_best_weights": True},
        "features": FEATURES, "data_path": str(Path(data_path).resolve()),
        "data_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        "splits": {name: {"rows": len(target), "churn_rate": float(target.mean()),
                          "row_indices": target.index.tolist()}
                   for name, target in [("train", y_train), ("validation", y_val), ("test", y_test)]},
        "versions": {"keras_tuner": kt.__version__, "tensorflow": tf.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "histories": histories, "elapsed_seconds": time.perf_counter() - started,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    save_tuning_plots(histories, y_test, probabilities, output, threshold)
    print(f"\nBest trial hyperparameters: {best_trial.hyperparameters.values}")
    print(f"Selected by exact validation ROC-AUC: {selected}")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Results saved to {output.resolve()}")
    return validation, results, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "Churn_Modelling.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "ann_tuning_results")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    run_tuning(args.data, args.output, args.trials, args.epochs,
               args.patience, args.seed, args.threshold)
