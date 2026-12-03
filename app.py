from hashlib import sha256
from pathlib import Path
import logging
import pandas as pd
import streamlit as st
from data_pipeline import ROOT, FEATURES
from business_analytics import explain_customer, explanation_background
from dashboard_views import render_business_dashboard, render_explanation
from prediction_service import (
    SAMPLE, MAX_BATCH_ROWS, InputError, artifact_signature, batch_results,
    discover_models, load_bundle, model_metrics, parse_csv, predict_probabilities,
    read_json, select_best_model, validate_inputs,
)

st.set_page_config(page_title="Churn Studio", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Loading prediction model…")
def cached_bundle(spec, signature):
    return load_bundle(spec)


@st.cache_data
def cached_dataset_summary(path, modified):
    frame = pd.read_csv(path)
    synthetic = int(frame.IsSynthetic.sum()) if "IsSynthetic" in frame else 0
    return len(frame), synthetic, float(frame.Exited.mean())


@st.cache_data(show_spinner="Preparing portfolio dashboard…", max_entries=3)
def cached_default_portfolio(path, modified, size, spec, signature):
    frame = pd.read_csv(path)
    clean = validate_inputs(frame)
    probabilities = predict_probabilities(cached_bundle(spec, signature), clean)
    portfolio = frame.copy()
    portfolio[FEATURES] = clean
    portfolio["Prediction_ChurnProbability"] = probabilities
    return portfolio


def score(frame, spec):
    clean = validate_inputs(frame)
    return predict_probabilities(cached_bundle(spec, artifact_signature(spec)), clean)


def show_error(exc):
    if isinstance(exc, InputError):
        st.error(str(exc))
        if not exc.issues.empty:
            st.dataframe(exc.issues.head(100), hide_index=True, width="stretch")
            st.download_button("Download validation errors", exc.issues.to_csv(index=False).encode(),
                               "validation_errors.csv", "text/csv", key="validation_errors")
    else:
        logging.exception("Prediction service failure")
        st.error("Prediction could not be completed. Please check the prediction service setup and try again.")


st.title("Churn Studio")
st.caption("Assess customer churn, score a portfolio, and understand customer risk.")
specs = discover_models()
if not specs:
    st.error("No trained model is available. Train the comparison models to enable predictions.")
    st.code("python compare_models.py", language="bash")
    st.stop()

try:
    selected, spec = select_best_model(specs)
except ValueError:
    st.error("Prediction setup is incomplete. Generate validation results before using the app.")
    st.stop()

with st.sidebar:
    st.subheader("Prediction settings")
    st.caption("The best available predictor is selected automatically using validation performance.")
    threshold = st.slider("Churn alert threshold", 0.05, 0.95, 0.50, 0.05, key="threshold",
                          help="Flag a customer when predicted churn probability is at least this value. Lower values flag more customers.")
    metadata = read_json(Path(spec["directory"]) / "run_metadata.json")
    training_rows = metadata.get("splits", {}).get("train", {}).get("rows")
    if training_rows:
        st.caption(f"Model training rows: {training_rows:,}")
    st.caption("Threshold changes affect alerts, not probability estimates.")
    st.divider()
    st.caption("Predictions support customer review. They are estimates, not certain outcomes.")

try:
    model_key = (selected, artifact_signature(spec))
except OSError as exc:
    show_error(exc)
    st.stop()

portfolio = None
business, single, batch, performance, dataset = st.tabs(["Business analytics", "Customer prediction", "Batch CSV", "Prediction quality", "Dataset"])
with single:
    form_column, result_column = st.columns([1.4, 1], gap="large")
    with form_column:
        st.subheader("Customer profile")
        with st.form("customer_form"):
            left, right = st.columns(2)
            with left:
                geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
                age = st.number_input("Age", 18, 100, 40)
                credit = st.number_input("Credit score", 350, 850, 650)
                balance = st.number_input("Balance", min_value=0.0, max_value=1000000000.0, value=60000.0, step=1000.0)
                products = st.selectbox("Number of products", [1, 2, 3, 4], index=1)
            with right:
                gender = st.selectbox("Gender", ["Male", "Female"])
                tenure = st.number_input("Tenure (years)", 0, 10, 5)
                salary = st.number_input("Estimated annual salary", min_value=0.0, max_value=1000000000.0, value=50000.0, step=1000.0)
                card = st.checkbox("Has credit card", value=True)
                active = st.checkbox("Active member", value=True)
            submitted = st.form_submit_button("Predict churn", type="primary", width="stretch")
        if submitted:
            st.session_state.pop("single_prediction", None)
            frame = pd.DataFrame([dict(CreditScore=credit, Age=age, Tenure=tenure, Balance=balance,
                                       NumOfProducts=products, HasCrCard=int(card), IsActiveMember=int(active),
                                       EstimatedSalary=salary, Geography=geography, Gender=gender)])
            try:
                with st.spinner("Scoring customer…"):
                    probability = float(score(frame, spec)[0])
                st.session_state.single_prediction = {"key": model_key, "probability": probability, "profile": frame}
            except Exception as exc:
                show_error(exc)
    with result_column:
        st.subheader("Prediction")
        result = st.session_state.get("single_prediction")
        if result and result["key"] == model_key:
            probability = result["probability"]
            st.metric("Estimated churn probability", f"{probability:.1%}")
            st.progress(probability)
            if probability >= threshold:
                st.warning("Flagged for churn review")
            else:
                st.success("Below the churn alert threshold")
            st.caption(f"Alert threshold: {threshold:.0%}")
            st.caption("Result for the last submitted profile. Submit again after editing the form.")
            with st.expander("Submitted profile"):
                st.dataframe(result["profile"], hide_index=True, width="stretch")
        else:
            st.info("Complete the profile and select Predict churn to see a result.")

with single:
    saved = st.session_state.get("single_prediction")
    if saved and saved["key"] == model_key:
        st.divider()
        st.subheader("Why this prediction? (SHAP)")
        explanation_key = (model_key, sha256(saved["profile"].to_csv(index=False).encode()).hexdigest())
        if st.button("Explain this prediction", key="explain_customer"):
            st.session_state.pop("customer_explanation", None)
            try:
                with st.spinner("Computing SHAP feature contributions…"):
                    background = explanation_background(spec)
                    explained = explain_customer(cached_bundle(spec, artifact_signature(spec)), saved["profile"], background)
                st.session_state.customer_explanation = {"key": explanation_key, "result": explained}
            except Exception as exc:
                logging.exception("SHAP explanation failure")
                st.error("The prediction is available, but its explanation could not be computed. Please try again.")
        explanation = st.session_state.get("customer_explanation")
        if explanation and explanation["key"] == explanation_key:
            render_explanation(explanation["result"])

with batch:
    st.subheader("Score customers from a CSV")
    st.write(f"Upload up to {MAX_BATCH_ROWS:,} customer rows. Use the template column names; extra columns are retained in the download and excluded from prediction.")
    st.download_button("Download CSV template", pd.DataFrame([SAMPLE])[FEATURES].to_csv(index=False).encode(),
                       "churn_template.csv", "text/csv", key="template")
    upload = st.file_uploader("Customer CSV", type=["csv"], key="batch_upload")
    if upload is not None:
        content = upload.getvalue()
        batch_key = (sha256(content).hexdigest(), model_key)
        try:
            uploaded_frame = parse_csv(content)
            st.caption(f"{len(uploaded_frame):,} rows uploaded")
            st.dataframe(uploaded_frame.head(5), hide_index=True, width="stretch")
            if st.button("Predict batch", type="primary"):
                st.session_state.pop("batch_prediction", None)
                with st.spinner(f"Scoring {len(uploaded_frame):,} customers…"):
                    probabilities = score(uploaded_frame, spec)
                st.session_state.batch_prediction = {"key": batch_key, "probabilities": probabilities}
                st.session_state.dashboard_source = "Uploaded CSV"
            result = st.session_state.get("batch_prediction")
            if result and result["key"] == batch_key:
                scored = batch_results(uploaded_frame, result["probabilities"], threshold)
                portfolio = scored.copy()
                portfolio[FEATURES] = validate_inputs(uploaded_frame)
                a, b, c = st.columns(3)
                flagged_count = int(scored.Prediction_ChurnFlag.sum())
                a.metric("Customers scored", f"{len(scored):,}")
                b.metric("Flagged for review", f"{flagged_count:,}")
                c.metric("Flagged share", f"{flagged_count / len(scored):.1%}")
                st.dataframe(scored.head(100), hide_index=True, width="stretch")
                st.caption(f"Preview: up to 100 rows. Download: all rows. Alert threshold: {threshold:.0%}.")
                st.download_button("Download all predictions", scored.to_csv(index=False).encode(),
                                   "churn_predictions.csv", "text/csv", key="batch_download", type="primary")
        except Exception as exc:
            st.session_state.pop("batch_prediction", None)
            show_error(exc)

with business:
    sources = ["Source dataset"] + (["Uploaded CSV"] if portfolio is not None else [])
    if st.session_state.get("dashboard_source") not in sources:
        st.session_state.dashboard_source = "Source dataset"
    source = st.radio("Dashboard data", sources, key="dashboard_source", horizontal=True)
    dashboard_context = (source, model_key, batch_key if source == "Uploaded CSV" else None)
    if st.session_state.get("dashboard_context") != dashboard_context:
        for key in ["business_geography", "business_risk", "business_origin"]:
            st.session_state.pop(key, None)
        st.session_state.dashboard_context = dashboard_context
    if source == "Source dataset":
        try:
            path = ROOT / "Churn_Modelling.csv"
            stats = path.stat()
            default_portfolio = cached_default_portfolio(str(path), stats.st_mtime_ns,
                                                         stats.st_size, spec, model_key[1])
            render_business_dashboard(default_portfolio, threshold, "Source dataset")
            st.caption("All source records are scored for portfolio analytics, including records used during training. These dashboard figures are descriptive; held-out evaluation is shown in Prediction quality.")
        except Exception as exc:
            show_error(exc)
    else:
        render_business_dashboard(portfolio, threshold, "Uploaded CSV")

with performance:
    st.subheader("Held-out prediction quality")
    metrics = model_metrics({selected: spec})
    if metrics.empty:
        st.info("No evaluation report is available. Run compare_models.py to generate one.")
    else:
        columns = st.columns(5)
        for column, (metric, label) in zip(columns, [("roc_auc", "ROC-AUC"), ("accuracy", "Accuracy"),
                                                   ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]):
            column.metric(label, f"{float(metrics.iloc[0][metric]):.3f}")
        st.caption("Saved test results use the training run's evaluation threshold, usually 0.50. The sidebar threshold affects live predictions only. Automatic selection uses validation ROC-AUC, not these test scores.")
        with st.expander("How to read the metrics"):
            st.write("ROC-AUC measures how well churners rank above non-churners. Precision is the share of churn alerts that are correct. Recall is the share of actual churners detected. F1 balances precision and recall.")

with dataset:
    st.subheader("Dataset overview")
    for title, path in [("Source dataset", ROOT / "Churn_Modelling.csv"),
                        ("Expanded dataset", ROOT / "data" / "expanded" / "Churn_Modelling_100k.csv")]:
        if path.is_file():
            rows, synthetic, churn = cached_dataset_summary(str(path), path.stat().st_mtime_ns)
            st.markdown(f"**{title}**")
            a, b, c = st.columns(3)
            a.metric("Rows", f"{rows:,}")
            b.metric("Synthetic rows", f"{synthetic:,}")
            c.metric("Churn share", f"{churn:.1%}")
    report = read_json(ROOT / "data" / "expanded" / "quality_report.json")
    if report and not (ROOT / "data" / "expanded" / "Churn_Modelling_100k.csv").is_file():
        st.markdown("**Expanded dataset summary**")
        a, b = st.columns(2)
        a.metric("Generated dataset rows", f"{report['total_rows']:,}")
        b.metric("Generated synthetic rows", f"{report['synthetic_rows']:,}")
        st.caption("Generation summary; the expanded CSV is retained in the development project.")
    st.info("Expanded data includes 90,000 synthetic training rows. Models use it only after a new training run; the dataset's availability does not mean a model was trained on it.")
    st.caption("Synthetic data reflects source patterns. Validation and test partitions contain original records only.")
    quality = ROOT / "data" / "expanded" / "distribution_checks.png"
    if quality.is_file():
        with st.expander("Source and synthetic training distributions"):
            st.image(str(quality), width="stretch")
