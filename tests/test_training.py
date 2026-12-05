import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_data, prepare_features_and_target, split_data
from src.training import build_experiments, save_pipeline


class TrainingTests(unittest.TestCase):
    def test_pipelines_and_grid_sizes(self):
        experiments = build_experiments()
        self.assertEqual(set(experiments), {"knn", "decision_tree", "random_forest"})
        expected_sizes = {"knn": 12, "decision_tree": 16, "random_forest": 12}
        for name, (pipeline, grid) in experiments.items():
            with self.subTest(name=name):
                self.assertIsInstance(pipeline, Pipeline)
                self.assertEqual(len(ParameterGrid(grid)), expected_sizes[name])
                numeric_transformer = pipeline.named_steps["preprocessing"].transformers[1][1]
                if name == "knn":
                    self.assertIsInstance(numeric_transformer, StandardScaler)
                else:
                    self.assertEqual(numeric_transformer, "passthrough")

    def test_fit_save_and_predict_with_original_features(self):
        features, target = prepare_features_and_target(load_data())
        features_train, _, target_train, _ = split_data(features, target)
        sample_index = target_train.groupby(target_train).head(30).index
        sample = features_train.loc[sample_index]
        labels = target_train.loc[sample_index]
        for name, (pipeline, _) in build_experiments().items():
            with self.subTest(name=name), TemporaryDirectory() as directory:
                if name == "random_forest":
                    pipeline.set_params(model__n_estimators=3)
                pipeline.fit(sample, labels)
                path = Path(directory) / f"{name}.joblib"
                loaded = save_pipeline(pipeline, path)
                self.assertTrue(path.is_file())
                self.assertEqual(list(loaded.feature_names_in_), list(sample.columns))
                np.testing.assert_array_equal(loaded.classes_, [0, 1])
                predictions = loaded.predict(sample)
                self.assertTrue(set(predictions).issubset({0, 1}))
                np.testing.assert_array_equal(predictions, pipeline.predict(sample))
                probabilities = loaded.predict_proba(sample)
                self.assertEqual(probabilities.shape, (len(sample), 2))
                np.testing.assert_allclose(probabilities.sum(axis=1), 1)
                np.testing.assert_allclose(probabilities[:, 1], pipeline.predict_proba(sample)[:, 1])
