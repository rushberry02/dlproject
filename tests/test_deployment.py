"""Check the portable production bundle independently of development artifacts."""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
import data_pipeline
import business_analytics
import prediction_service

ROOT = data_pipeline.ROOT
BUNDLE = ROOT / 'deployment' / 'bundle'


class DeploymentTests(unittest.TestCase):
    def test_export_hashes_predictions_and_relative_training_path(self):
        manifest = json.loads((ROOT / 'deployment' / 'manifest.json').read_text())
        for relative, expected in manifest['files'].items():
            self.assertEqual(hashlib.sha256((BUNDLE / relative).read_bytes()).hexdigest(), expected)
        specs = prediction_service.discover_models(BUNDLE)
        self.assertEqual(len(specs), 1)
        _, spec = prediction_service.select_best_model(specs)
        metadata = prediction_service.read_json(Path(spec['directory']) / 'run_metadata.json')
        self.assertFalse(Path(metadata['data_file']).is_absolute())
        expected = pd.read_csv(Path(spec['directory']) / 'test_predictions.csv').head(32)
        source = pd.read_csv(BUNDLE / 'Churn_Modelling.csv')
        actual = prediction_service.predict_probabilities(prediction_service.load_bundle(spec),
            prediction_service.validate_inputs(source.loc[expected.source_row_index]))
        np.testing.assert_allclose(actual, expected[spec['name'] + '_probability'], atol=1e-6)
        with patch.object(business_analytics, 'ROOT', BUNDLE):
            background = business_analytics.explanation_background(spec)
        self.assertEqual(len(background), 32)

    def test_production_only_app_starts_scores_and_explains(self):
        discover = prediction_service.discover_models
        with patch.object(data_pipeline, 'ROOT', BUNDLE), \
             patch.object(business_analytics, 'ROOT', BUNDLE), \
             patch.object(prediction_service, 'discover_models', side_effect=lambda: discover(BUNDLE)):
            app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=120).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertTrue(any(m.label == 'Total customers' and m.value == '10,000' for m in app.metric))
            next(b for b in app.button if b.label == 'Predict churn').click().run()
            next(b for b in app.button if b.label == 'Explain this prediction').click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertTrue(any(b.label == 'Download SHAP contributions' for b in app.download_button))


if __name__ == '__main__':
    unittest.main()
