"""Portfolio aggregation and model-agnostic probability-space SHAP explanations."""
from pathlib import Path, PureWindowsPath
import numpy as np
import pandas as pd
from data_pipeline import ROOT, FEATURES
from prediction_service import predict_probabilities, read_json, validate_inputs

RISK_ORDER = ["High", "Medium", "Low"]
RISK_COLORS = ["#DC2626", "#EAB308", "#16A34A"]
LABELS = {"CreditScore": "Credit score", "Age": "Age", "Tenure": "Tenure",
          "Balance": "Account balance", "NumOfProducts": "Number of products",
          "HasCrCard": "Credit card", "IsActiveMember": "Active membership",
          "EstimatedSalary": "Estimated salary", "Geography": "Geography", "Gender": "Gender"}
CATEGORIES = {"Geography": ["France", "Germany", "Spain"], "Gender": ["Female", "Male"]}


def portfolio_summary(frame, high_threshold):
    if not 0 < high_threshold < 1:
        raise ValueError("Risk threshold must be between zero and one.")
    result = frame.copy()
    p = pd.to_numeric(result["Prediction_ChurnProbability"], errors="raise")
    if not np.isfinite(p).all() or not p.between(0, 1).all():
        raise ValueError("Portfolio probabilities must be finite and between zero and one.")
    result["RiskSegment"] = np.select([p >= high_threshold, p >= high_threshold / 2], ["High", "Medium"], default="Low")
    result["Prediction_ChurnFlag"] = (p >= high_threshold).astype(int)
    counts = result.RiskSegment.value_counts().reindex(RISK_ORDER, fill_value=0)
    risks = counts.rename_axis("Risk").reset_index(name="Customers")
    risks["Share"] = risks.Customers / len(result) if len(result) else 0.0
    geography = result.groupby("Geography", observed=True).agg(
        Customers=("Prediction_ChurnProbability", "size"),
        MeanProbability=("Prediction_ChurnProbability", "mean"),
        AlertShare=("Prediction_ChurnFlag", "mean"),
    ).reset_index().sort_values("MeanProbability", ascending=False)
    return result, risks, geography


def explanation_background(spec, max_rows=32):
    metadata = read_json(Path(spec["directory"]) / "run_metadata.json")
    indices = metadata.get("splits", {}).get("train", {}).get("row_indices")
    path = metadata.get("data_file", metadata.get("data_path"))
    if not indices or not path:
        raise ValueError("SHAP needs the training dataset and split metadata from a comparison or tuning run.")
    candidates = [ROOT / path, Path(path), ROOT / PureWindowsPath(path).name,
                  ROOT / "data" / "expanded" / PureWindowsPath(path).name]
    dataset = next((candidate for candidate in candidates if candidate.is_file()), None)
    if dataset is None:
        raise ValueError("The recorded training dataset is not available for explanations.")
    source = pd.read_csv(dataset)
    background = source.loc[indices]
    if "IsSynthetic" in background:
        background = background.loc[background.IsSynthetic.eq(0)]
    if background.empty:
        raise ValueError("No original training records are available as an explanation baseline.")
    return validate_inputs(background.sample(min(max_rows, len(background)), random_state=42))


def explain_customer(bundle, profile, background, permutations=10):
    import shap
    customer = validate_inputs(profile)
    background = validate_inputs(background)
    if len(customer) != 1:
        raise ValueError("Explain one submitted customer at a time.")

    def encode(frame):
        encoded = frame[FEATURES].copy()
        for col, categories in CATEGORIES.items():
            encoded[col] = encoded[col].map({name: i for i, name in enumerate(categories)})
        return encoded.to_numpy(dtype=float)

    def predict(matrix):
        decoded = pd.DataFrame(np.asarray(matrix), columns=FEATURES)
        for col, categories in CATEGORIES.items():
            codes = decoded[col].round().astype(int).to_numpy()
            decoded[col] = np.asarray(categories)[codes]
        return predict_probabilities(bundle, decoded)

    # Raw categorical features are masked as a unit, avoiding invalid partial one-hot vectors.
    masker = shap.maskers.Independent(encode(background), max_samples=len(background))
    explainer = shap.Explainer(predict, masker, algorithm="permutation", feature_names=FEATURES, seed=42)
    explanation = explainer(encode(customer), max_evals=(2 * len(FEATURES) + 1) * permutations,
                            batch_size=256, silent=True)
    values = np.asarray(explanation.values[0], dtype=float)
    baseline = float(np.asarray(explanation.base_values).reshape(-1)[0])
    probability = float(predict_probabilities(bundle, customer)[0])
    if not np.isfinite(values).all() or not np.isclose(baseline + values.sum(), probability, atol=1e-5):
        raise ValueError("The explanation did not reconcile with the model probability.")
    rows = []
    for i, feature in enumerate(FEATURES):
        value = customer[feature].iloc[0]
        if feature in ["HasCrCard", "IsActiveMember"]:
            value = "Yes" if value else "No"
        rows.append({"Feature": LABELS[feature], "Value": str(value),
                     "Contribution_pp": float(values[i] * 100),
                     "Direction": "Raises churn probability" if values[i] >= 0 else "Lowers churn probability"})
    table = pd.DataFrame(rows).sort_values("Contribution_pp", key=abs, ascending=False)
    return {"baseline": baseline, "probability": probability, "contributions": table,
            "background_rows": len(background), "permutations": permutations}
