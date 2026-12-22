"""Offline regression checks against the archived endpoint responses."""
import hashlib
import json
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
from client import load_model, predict, deployment_schema, config, deployment_encoder

class TestWorkshop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()
        cls.sample = json.loads(Path("examples/technician.json").read_text())

    def test_example(self):
        result = predict(self.sample, model=self.model)
        self.assertEqual(result["class"], 0)
        self.assertAlmostEqual(result["score"], 0.0006255756015889347, places=7)

    def test_valid(self):
        for _, row in pd.read_csv("six_valid_cloud_tests.csv").iterrows():
            case = row[deployment_schema["original_features"]].to_dict()
            result = predict(case, model=self.model)
            self.assertEqual(result["class"], row["Expected Class"])
            self.assertAlmostEqual(result["score"], row["Model Score"], places=6)

    def test_invalid(self):
        for field, value, reason in [
            ("Torque [Nm]", None, "Missing field"),
            ("Type", "X", "Unsupported Type"),
            ("Air temperature [K]", "ABC", "Non-numeric"),
            ("Torque [Nm]", float("inf"), "Non-finite"),
        ]:
            case = self.sample.copy()
            if value is None:
                del case[field]
            else:
                case[field] = value
            with self.assertRaisesRegex(ValueError, reason):
                predict(case, model=self.model)

    def test_cloud_export(self):
        source = Path("ai4i2020.csv")
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), deployment_schema["dataset_checksum"])
        saved = pd.read_csv("evaluation_results/deployed_test_predictions.csv")
        self.assertEqual(saved["Original Index"].nunique(), 1500)
        self.assertEqual(len(saved), 1500)
        records = pd.read_csv(source).loc[saved["Original Index"]]
        types = deployment_encoder.transform(records[["Type"]])
        features = np.column_stack([types, records[deployment_schema["original_features"][1:]]])
        scores = self.model.predict(xgb.DMatrix(features, nthread=1))
        np.testing.assert_allclose(scores, saved["Model Score"], atol=1e-7, rtol=0)
        preds = (scores >= config["threshold"]).astype(int)
        np.testing.assert_array_equal(preds, saved["Predicted Class"])
        y = records["Machine failure"]
        np.testing.assert_array_equal(confusion_matrix(y, preds), [[1442,7],[14,37]])
        self.assertAlmostEqual(roc_auc_score(y,scores), 0.9803380289313793)
        self.assertAlmostEqual(average_precision_score(y,scores), 0.8359712698282545)

if __name__ == "__main__":
    unittest.main()
