"""Validated inference for the Streamlit app; TensorFlow loads only when needed."""
import csv
from io import StringIO
import json
from pathlib import Path
import pickle
import joblib
import numpy as np
import pandas as pd
from data_pipeline import ROOT, FEATURES

MAX_BATCH_ROWS = 100000
BOUNDS = {"CreditScore": (350, 850), "Age": (18, 100), "Tenure": (0, 10),
          "Balance": (0, 1e9), "NumOfProducts": (1, 4), "HasCrCard": (0, 1),
          "IsActiveMember": (0, 1), "EstimatedSalary": (0, 1e9)}
INTEGERS = ["CreditScore", "Age", "Tenure", "NumOfProducts", "HasCrCard", "IsActiveMember"]
SAMPLE = dict(CreditScore=650, Age=40, Tenure=5, Balance=60000.0, NumOfProducts=2,
              HasCrCard=1, IsActiveMember=1, EstimatedSalary=50000.0, Geography="France", Gender="Male")


class InputError(ValueError):
    def __init__(self, message, issues=None):
        super().__init__(message)
        self.issues = issues if issues is not None else pd.DataFrame()


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def discover_models(root=ROOT):
    specs = {}
    files = {"Logistic Regression": ("logistic_regression.joblib", "sklearn"),
             "Random Forest": ("random_forest.joblib", "sklearn"),
             "XGBoost": ("xgboost.json", "xgboost"), "ANN": ("ann.keras", "keras")}
    for directory in sorted(Path(root).glob("comparison_results*")):
        if not (directory / "preprocessor.joblib").is_file():
            continue
        suffix = "" if directory.name == "comparison_results" else f" · {directory.name.removeprefix('comparison_results_')}"
        for name, (filename, kind) in files.items():
            if (directory / filename).is_file():
                specs[name + suffix] = dict(name=name, model=str(directory / filename), kind=kind,
                                            preprocessor=str(directory / "preprocessor.joblib"), directory=str(directory))
    for parent in sorted(Path(root).glob("ann_tuning_results*")):
        for metadata in sorted(parent.glob("run_*/run_metadata.json"), reverse=True):
            directory = metadata.parent
            if all((directory / name).is_file() for name in ["tuned_ann.keras", "preprocessor.joblib"]):
                suffix = "" if parent.name == "ann_tuning_results" else f" · {parent.name.removeprefix('ann_tuning_results_')}"
                specs["Tuned ANN" + suffix] = dict(name="Tuned ANN", model=str(directory / "tuned_ann.keras"),
                    kind="keras", preprocessor=str(directory / "preprocessor.joblib"), directory=str(directory))
                break
    if not specs and all((Path(root) / n).is_file() for n in
                         ["model.h5", "scaler.pkl", "label_encoder_gender.pkl", "onehot_encoder_geo.pkl"]):
        specs["Original ANN"] = dict(name="Original ANN", model=str(Path(root) / "model.h5"), kind="legacy", directory=str(root))
    return specs


def artifact_signature(spec):
    paths = [Path(spec["model"])]
    if spec["kind"] == "legacy":
        paths += [Path(spec["directory"]) / n for n in ["scaler.pkl", "label_encoder_gender.pkl", "onehot_encoder_geo.pkl"]]
    else:
        paths.append(Path(spec["preprocessor"]))
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths)


def select_best_model(specs):
    """Rank available artifacts by validation ROC-AUC, never test performance."""
    candidates = []
    for label, spec in specs.items():
        try:
            metrics = pd.read_csv(Path(spec["directory"]) / "validation_metrics.csv")
            scores = pd.to_numeric(metrics.loc[metrics.model.eq(spec["name"]), "roc_auc"], errors="coerce")
            scores = scores.loc[np.isfinite(scores) & scores.between(0, 1)]
            if not scores.empty:
                candidates.append((float(scores.iloc[0]), label))
        except (OSError, ValueError, KeyError):
            continue
    if candidates:
        # Alphabetical tie-break keeps selection stable across discovery order changes.
        selected = sorted(candidates, key=lambda item: (-item[0], item[1]))[0][1]
        return selected, specs[selected]
    if len(specs) == 1:
        selected = next(iter(specs))
        return selected, specs[selected]
    raise ValueError("Validation results are required to select among multiple prediction models.")


def load_bundle(spec):
    if spec["kind"] in ["keras", "legacy"]:
        import tensorflow as tf
        model = tf.keras.models.load_model(spec["model"], compile=False)
    elif spec["kind"] == "xgboost":
        from xgboost import XGBClassifier
        model = XGBClassifier(n_jobs=4)
        model.load_model(spec["model"])
    else:
        model = joblib.load(spec["model"])
    bundle = dict(model=model, kind=spec["kind"])
    if spec["kind"] == "legacy":
        for key, filename in [("scaler", "scaler.pkl"), ("gender", "label_encoder_gender.pkl"), ("geography", "onehot_encoder_geo.pkl")]:
            with (Path(spec["directory"]) / filename).open("rb") as file:
                bundle[key] = pickle.load(file)
    else:
        bundle["preprocessor"] = joblib.load(spec["preprocessor"])
    return bundle


def parse_csv(content):
    try:
        text = content.decode("utf-8-sig")
        header = next(csv.reader(StringIO(text)))
        if len(header) != len(set(header)):
            raise InputError("The CSV has duplicate column names. Use one column per feature.")
        frame = pd.read_csv(StringIO(text), nrows=MAX_BATCH_ROWS + 1)
    except InputError:
        raise
    except (UnicodeError, ValueError, StopIteration, csv.Error) as exc:
        raise InputError("Upload a readable UTF-8 CSV with a header row.") from exc
    if len(frame) > MAX_BATCH_ROWS:
        raise InputError(f"Upload at most {MAX_BATCH_ROWS:,} rows per batch.")
    return frame


def validate_inputs(frame):
    if frame.empty:
        raise InputError("The file has no customer rows.")
    if frame.columns.duplicated().any():
        raise InputError("Duplicate feature columns are not supported.")
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise InputError("Missing required columns: " + ", ".join(missing))
    clean = frame[FEATURES].copy().reset_index(drop=True)
    issues = []
    for col, (low, high) in BOUNDS.items():
        values = pd.to_numeric(clean[col], errors="coerce")
        valid = (np.isfinite(values) & values.between(low, high)).fillna(False)
        if col in INTEGERS:
            valid &= values.eq(values.round())
        for row in np.flatnonzero(~valid.to_numpy()):
            issues.append({"CSV row": int(row + 2), "Column": col,
                           "Issue": f"Enter {'a whole number' if col in INTEGERS else 'a number'} from {low:g} to {high:g}."})
        clean[col] = values
    for col, allowed in [("Geography", ["France", "Germany", "Spain"]), ("Gender", ["Female", "Male"])]:
        clean[col] = clean[col].astype("string").str.strip().str.title()
        for row in np.flatnonzero(~clean[col].isin(allowed).to_numpy()):
            issues.append({"CSV row": int(row + 2), "Column": col, "Issue": "Use " + ", ".join(allowed) + "."})
    if issues:
        raise InputError(f"Fix {len(issues):,} invalid value(s) before predicting. No rows were scored.", pd.DataFrame(issues))
    return clean


def predict_probabilities(bundle, clean):
    if bundle["kind"] == "legacy":
        encoded = clean.drop(columns="Geography").copy()
        encoded["Gender"] = bundle["gender"].transform(clean.Gender)
        geo = bundle["geography"].transform(clean[["Geography"]])
        if hasattr(geo, "toarray"):
            geo = geo.toarray()
        encoded = pd.concat([encoded, pd.DataFrame(geo, columns=bundle["geography"].get_feature_names_out(["Geography"]))], axis=1)
        matrix = bundle["scaler"].transform(encoded[bundle["scaler"].feature_names_in_])
    else:
        matrix = bundle["preprocessor"].transform(clean).astype(np.float32)
    if bundle["kind"] in ["keras", "legacy"]:
        probabilities = bundle["model"].predict(matrix, batch_size=512, verbose=0).ravel()
    else:
        column = list(bundle["model"].classes_).index(1)
        probabilities = bundle["model"].predict_proba(matrix)[:, column]
    probabilities = np.asarray(probabilities, dtype=float)
    if len(probabilities) != len(clean) or not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("The model returned invalid probabilities.")
    return probabilities


def batch_results(frame, probabilities, threshold):
    result = frame.reset_index(drop=True).copy()
    result["Prediction_ChurnProbability"] = probabilities
    result["Prediction_ChurnFlag"] = (probabilities >= threshold).astype(int)
    return result


def model_metrics(specs):
    rows = []
    for label, spec in specs.items():
        try:
            metrics = pd.read_csv(Path(spec["directory"]) / "test_metrics.csv")
            match = metrics.loc[metrics.model.eq(spec["name"])]
            if not match.empty:
                rows.append({"Model": label, **match.iloc[0].drop(labels="model").to_dict()})
        except (OSError, ValueError, KeyError):
            continue
    return pd.DataFrame(rows)
