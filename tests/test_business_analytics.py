"""Validate business aggregates and actual SHAP probability reconciliation."""
import unittest
import json
from pathlib import Path
import numpy as np
import pandas as pd
from business_analytics import explain_customer, explanation_background, portfolio_summary
from prediction_service import SAMPLE, discover_models, load_bundle
from data_pipeline import ROOT


class BusinessAnalyticsTests(unittest.TestCase):
    def test_threshold_boundaries_and_geography_denominators(self):
        data = pd.DataFrame({"Geography": ["France"] * 3 + ["Germany"] * 3,
                             "Prediction_ChurnProbability": [0, .249, .25, .499, .5, 1]})
        scored, risk, geo = portfolio_summary(data, .5)
        self.assertEqual(scored.RiskSegment.tolist(), ["Low", "Low", "Medium", "Medium", "High", "High"])
        self.assertEqual(risk.Customers.tolist(), [2, 2, 2])
        self.assertAlmostEqual(risk.Share.sum(), 1)
        germany = geo.set_index("Geography").loc["Germany"]
        self.assertAlmostEqual(germany.MeanProbability, (.499 + .5 + 1) / 3)
        self.assertAlmostEqual(germany.AlertShare, 2 / 3)
        filtered, risks, geography = portfolio_summary(data.iloc[:3], .5)
        self.assertEqual(int(risks.Customers.sum()), 3)
        self.assertEqual(geography.Geography.tolist(), ["France"])
        empty, counts, geography = portfolio_summary(data.iloc[:0], .5)
        self.assertTrue(empty.empty and geography.empty)
        self.assertEqual(int(counts.Customers.sum()), 0)
        self.assertTrue(np.isfinite(counts.Share).all())

    def test_shap_reconciles_and_uses_only_training_background(self):
        specs = discover_models()
        for name in ["XGBoost", "Tuned ANN"]:
            if name not in specs:
                continue
            with self.subTest(model=name):
                spec = specs[name]
                background = explanation_background(spec, max_rows=12)
                source = pd.read_csv(ROOT / "Churn_Modelling.csv")
                metadata = json.loads((Path(spec['directory']) / 'run_metadata.json').read_text())
                training_ids = set(metadata['splits']['train']['row_indices'])
                matched = source.reset_index().merge(background, on=list(background.columns), how='inner')
                self.assertEqual(len(matched), 12)
                self.assertTrue(set(matched['index']) <= training_ids)
                self.assertEqual(len(background), 12)
                result = explain_customer(load_bundle(spec), pd.DataFrame([SAMPLE]), background, permutations=2)
                table = result["contributions"]
                self.assertEqual(len(table), 10)
                self.assertAlmostEqual(result["baseline"] + table.Contribution_pp.sum() / 100,
                                       result["probability"], places=5)
                self.assertTrue(np.isfinite(table.Contribution_pp).all())


if __name__ == "__main__":
    unittest.main()
