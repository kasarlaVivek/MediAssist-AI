import unittest

import numpy as np
import pandas as pd
import torch

from ml.classification.common import class_weights
from ml.classification.metrics import calculate_metrics, group_predictions


class ClassificationTests(unittest.TestCase):
    def test_metrics(self):
        metrics = calculate_metrics([0, 0, 1, 1], [0.1, 0.9, 0.7, 0.8])
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["recall_malignant"], 1.0)
        self.assertAlmostEqual(metrics["specificity"], 0.5)

    def test_baseline_and_invalid_data(self):
        metrics = calculate_metrics([0, 1], [1.0, 1.0])
        self.assertEqual(metrics["roc_auc"], 0.5)
        with self.assertRaises(ValueError):
            calculate_metrics([0, 1], [float("nan"), 0.8])

    def test_weights(self):
        self.assertTrue(torch.allclose(class_weights([0, 0, 1, 1, 1, 1]), torch.tensor([1.5, 0.75])))
        with self.assertRaises(ValueError):
            class_weights([1, 1])

    def test_groups(self):
        frame = pd.DataFrame({"patient_group": ["a", "a", "b"], "label": [0, 0, 1], "malignant_score": [.2, .4, .8]})
        groups = group_predictions(frame)
        np.testing.assert_allclose(groups.malignant_score, [.3, .8])
        frame.loc[1, "label"] = 1
        with self.assertRaises(ValueError):
            group_predictions(frame)


if __name__ == "__main__":
    unittest.main()
