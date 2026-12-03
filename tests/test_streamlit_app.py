"""Exercise actual Streamlit interactions and saved-model inference."""
import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from data_pipeline import ROOT
from prediction_service import (
    SAMPLE, InputError, discover_models, load_bundle, parse_csv,
    predict_probabilities, select_best_model, validate_inputs,
)


class StreamlitFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)

    def test_customer_batch_threshold_and_automatic_selection(self):
        at = self.app.run()
        self.assertFalse(at.exception)
        self.assertFalse(any(s.label == "Model" for s in at.selectbox))
        self.assertNotIn("Model comparison", [tab.label for tab in at.tabs])
        self.assertEqual(at.tabs[0].label, "Business analytics")
        self.assertTrue(any(m.label == "Total customers" and m.value == "10,000" for m in at.metric))
        self.assertEqual(at.radio(key="dashboard_source").value, "Source dataset")
        self.assertFalse(any(m.label == "Estimated churn probability" for m in at.metric))
        next(b for b in at.button if b.label == "Predict churn").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        original = at.session_state.single_prediction["probability"]
        next(b for b in at.button if b.label == "Explain this prediction").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertTrue(any(b.label == "Download SHAP contributions" for b in at.download_button))
        at.slider(key="threshold").set_value(0.95).run()
        self.assertEqual(at.session_state.single_prediction["probability"], original)
        self.assertTrue(any(m.label == "Estimated churn probability" for m in at.metric))
        specs = discover_models()
        selected, _ = select_best_model(specs)
        other = next(name for name in specs if name != selected)
        with patch("prediction_service.select_best_model", return_value=(other, specs[other])):
            at.run()
            self.assertFalse(any(m.label == "Estimated churn probability" for m in at.metric))
            self.assertFalse(any(b.label == "Download SHAP contributions" for b in at.download_button))
        content = pd.DataFrame([SAMPLE, {**SAMPLE, "Age": 55, "NumOfProducts": 1}]).to_csv(index=False).encode()
        at.file_uploader[0].set_value(("customers.csv", content, "text/csv")).run()
        self.assertTrue(any(m.label == "Total customers" and m.value == "10,000" for m in at.metric))
        next(b for b in at.button if b.label == "Predict batch").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertTrue(any(m.label == "Customers scored" and m.value == "2" for m in at.metric))
        self.assertTrue(any(b.label == "Download all predictions" for b in at.download_button))
        self.assertTrue(any(m.label == "Total customers" and m.value == "2" for m in at.metric))
        self.assertEqual(at.radio(key="dashboard_source").value, "Uploaded CSV")
        at.radio(key="dashboard_source").set_value("Source dataset").run()
        self.assertTrue(any(m.label == "Total customers" and m.value == "10,000" for m in at.metric))
        at.radio(key="dashboard_source").set_value("Uploaded CSV").run()
        self.assertTrue(any(b.label == "Download dashboard customer list" for b in at.download_button))
        visible_text = " ".join(str(element.value) for kind in
                                [at.caption, at.markdown, at.info, at.success, at.warning]
                                for element in kind)
        for name in ["Logistic Regression", "Random Forest", "XGBoost", "Tuned ANN"]:
            self.assertNotIn(name, visible_text)
        at.multiselect(key="business_geography").set_value([]).run()
        self.assertFalse(at.exception)
        self.assertTrue(any("No customers match" in message.value for message in at.info))
        at.multiselect(key="business_geography").set_value(["France"]).run()
        probabilities = at.session_state.batch_prediction["probabilities"].copy()
        at.slider(key="threshold").set_value(0.05).run()
        np.testing.assert_array_equal(probabilities, at.session_state.batch_prediction["probabilities"])
        invalid = pd.DataFrame([{**SAMPLE, "CreditScore": -1}]).to_csv(index=False).encode()
        at.file_uploader[0].set_value(("invalid.csv", invalid, "text/csv")).run()
        next(b for b in at.button if b.label == "Predict batch").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.error)
        self.assertFalse(any(b.label == "Download all predictions" for b in at.download_button))
        self.assertEqual(at.radio(key="dashboard_source").value, "Source dataset")
        at.multiselect(key="business_geography").set_value(["France", "Germany", "Spain"]).run()
        self.assertTrue(any(m.label == "Total customers" and m.value == "10,000" for m in at.metric))


class InferenceTests(unittest.TestCase):
    def test_automatic_selection_uses_validation_not_test_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            specs = {}
            for name, validation, test in [("Candidate A", .91, .70), ("Candidate B", .85, .99)]:
                directory = root / name
                directory.mkdir()
                specs[name] = {"name": name, "directory": str(directory)}
                pd.DataFrame([{"model": name, "roc_auc": validation}]).to_csv(directory / "validation_metrics.csv", index=False)
                pd.DataFrame([{"model": name, "roc_auc": test}]).to_csv(directory / "test_metrics.csv", index=False)
            self.assertEqual(select_best_model(specs)[0], "Candidate A")
            for spec in specs.values():
                (Path(spec['directory']) / 'validation_metrics.csv').unlink()
            with self.assertRaises(ValueError):
                select_best_model(specs)

    def test_all_available_models_reproduce_exported_predictions(self):
        source = pd.read_csv(ROOT / "Churn_Modelling.csv")
        for name, spec in discover_models().items():
            with self.subTest(model=name):
                expected = pd.read_csv(ROOT / spec["directory"] / "test_predictions.csv").head(32)
                rows = source.loc[expected.source_row_index].copy()
                rows["Exited"] = 1 - rows.Exited  # Target and metadata must never affect inference.
                clean = validate_inputs(rows)
                probability = predict_probabilities(load_bundle(spec), clean)
                np.testing.assert_allclose(probability, expected[spec["name"] + "_probability"], atol=1e-6)

    def test_invalid_values_and_csv_structure(self):
        for change in [{"Age": np.nan}, {"Balance": np.inf}, {"Gender": "unknown"},
                       {"HasCrCard": 2}, {"Tenure": 1.5}, {"CreditScore": -1}]:
            with self.subTest(change=change), self.assertRaises(InputError):
                validate_inputs(pd.DataFrame([{**SAMPLE, **change}]))
        with self.assertRaises(InputError):
            parse_csv(b"Age,Age\n20,40\n")
        with self.assertRaises(InputError):
            parse_csv(b"")
        with self.assertRaises(InputError):
            validate_inputs(pd.DataFrame({"Age": [40]}))
        clean = validate_inputs(pd.DataFrame([{**SAMPLE, "Geography": " france ", "Gender": "male"}]))
        self.assertEqual(clean.Geography.iloc[0], "France")
        self.assertEqual(clean.Gender.iloc[0], "Male")


if __name__ == "__main__":
    unittest.main()
