import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.evaluation import (
    METRICS,
    compare_validation_to_test,
    evaluate_predictions,
    load_pipelines,
    predict_with_scores,
    recover_test_set,
    save_results,
)

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "reports" / "training" / "experiment_metadata.json"


class EvaluationTests(unittest.TestCase):
    def test_known_metrics_and_confusion_matrix_order(self):
        target = pd.Series([0, 0, 0, 1, 1])
        predictions = np.array([0, 1, 0, 0, 1])
        scores = np.array([0.1, 0.8, 0.2, 0.4, 0.9])
        metrics, matrix = evaluate_predictions(target, predictions, scores)

        np.testing.assert_array_equal(matrix, [[2, 1], [1, 1]])
        self.assertEqual([metrics[key] for key in ("tn", "fp", "fn", "tp")], [2, 1, 1, 1])
        self.assertAlmostEqual(metrics["accuracy"], 0.6)
        for metric in ("precision", "recall", "f1"):
            self.assertAlmostEqual(metrics[metric], 0.5)
        self.assertAlmostEqual(metrics["roc_auc"], 5 / 6)

    def test_positive_score_uses_class_position(self):
        pipeline = Mock()
        pipeline.classes_ = np.array([1, 0])
        pipeline.predict.return_value = np.array([1, 0])
        pipeline.predict_proba.return_value = np.array([[0.8, 0.2], [0.1, 0.9]])
        features = pd.DataFrame({"example": [10, 20]})

        predictions, scores = predict_with_scores(pipeline, features)

        np.testing.assert_array_equal(predictions, [1, 0])
        np.testing.assert_allclose(scores, [0.8, 0.1])

    def test_rejects_mismatched_dataset_hash(self):
        metadata = json.loads(METADATA.read_text(encoding="utf-8"))
        metadata["dataset_sha256"] = "0" * 64
        with TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.json"
            path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                recover_test_set(path)

    def test_saved_models_predict_on_original_features(self):
        features, target = recover_test_set(METADATA)
        self.assertEqual(features.shape, (2000, 6))
        self.assertEqual(target.value_counts().to_dict(), {0: 1932, 1: 68})
        self.assertTrue(features.index.equals(target.index))
        sample = features.loc[target.groupby(target).head(5).index]
        pipelines = load_pipelines(ROOT / "models")
        self.assertEqual(set(pipelines), {"KNN", "Decision Tree", "Random Forest"})

        for name, pipeline in pipelines.items():
            with self.subTest(name=name):
                self.assertEqual(list(pipeline.feature_names_in_), list(features.columns))
                predictions, scores = predict_with_scores(pipeline, sample)
                self.assertEqual(predictions.shape, (len(sample),))
                self.assertTrue(set(predictions).issubset({0, 1}))
                self.assertTrue(np.all((scores >= 0) & (scores <= 1)))
                repeated_predictions, repeated_scores = predict_with_scores(pipeline, sample)
                np.testing.assert_array_equal(predictions, repeated_predictions)
                np.testing.assert_array_equal(scores, repeated_scores)

    def test_validation_comparison_and_result_persistence(self):
        target = pd.Series([0, 0, 1, 1])
        metrics, matrix = evaluate_predictions(
            target, np.array([0, 0, 0, 1]), np.array([0.1, 0.4, 0.3, 0.8])
        )
        test_metrics = pd.DataFrame([{"algorithm": "KNN", **metrics}])
        validation = {"algorithm": "KNN"}
        for metric in METRICS:
            validation[f"mean_validation_{metric}"] = 0.6123456789012345
            validation[f"std_validation_{metric}"] = 0.0234567890123456

        with TemporaryDirectory() as directory:
            root = Path(directory)
            validation_path = root / "cv_comparison.csv"
            pd.DataFrame([validation]).to_csv(validation_path, index=False)
            comparison = compare_validation_to_test(test_metrics, validation_path)
            f1 = comparison.set_index("metric").loc["f1"]
            self.assertEqual(f1["validation_mean"], validation["mean_validation_f1"])
            self.assertEqual(f1["validation_std"], validation["std_validation_f1"])
            self.assertAlmostEqual(f1["test_minus_validation"], metrics["f1"] - f1["validation_mean"])

            output = root / "evaluation"
            save_results(output, test_metrics, {"KNN": matrix}, comparison)
            pd.testing.assert_frame_equal(
                pd.read_csv(output / "test_comparison.csv", float_precision="round_trip"), test_metrics
            )
            pd.testing.assert_frame_equal(
                pd.read_csv(output / "validation_test_comparison.csv", float_precision="round_trip"),
                comparison,
            )
            saved_matrices = json.loads((output / "confusion_matrices.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_matrices["labels"], [0, 1])
            self.assertEqual(saved_matrices["rows"], "actual")
            self.assertEqual(saved_matrices["columns"], "predicted")
            self.assertEqual(saved_matrices["matrices"]["KNN"], [[2, 0], [1, 1]])
