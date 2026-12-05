import unittest

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    build_preprocessor,
    load_data,
    prepare_features_and_target,
    split_data,
    validate_columns,
)


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        cls.features, cls.target = prepare_features_and_target(cls.data)
        cls.split = split_data(cls.features, cls.target)

    def test_selects_only_operational_features(self):
        self.assertEqual(
            list(self.features.columns),
            [
                "Type",
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Tool wear [min]",
            ],
        )
        excluded_columns = {"UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"}
        self.assertTrue(excluded_columns.isdisjoint(self.features.columns))

    def test_separates_target(self):
        self.assertNotIn("Machine failure", self.features.columns)
        pd.testing.assert_series_equal(self.target, self.data["Machine failure"])
        self.assertEqual(set(self.target.unique()), {0, 1})

    def test_missing_columns_are_reported(self):
        incomplete_data = self.data.drop(columns=["Type", "Machine failure"])
        with self.assertRaisesRegex(ValueError, "Type, Machine failure"):
            validate_columns(incomplete_data)

    def test_stratified_split_is_reproducible_and_disjoint(self):
        features_train, features_test, target_train, target_test = self.split
        self.assertEqual(target_train.value_counts().to_dict(), {0: 7729, 1: 271})
        self.assertEqual(target_test.value_counts().to_dict(), {0: 1932, 1: 68})
        self.assertTrue(features_train.index.intersection(features_test.index).empty)
        self.assertEqual(len(features_train) + len(features_test), len(self.data))
        pd.testing.assert_index_equal(features_train.index, target_train.index)
        pd.testing.assert_index_equal(features_test.index, target_test.index)
        repeated_train, repeated_test, _, _ = split_data(self.features, self.target)
        pd.testing.assert_index_equal(repeated_train.index, features_train.index)
        pd.testing.assert_index_equal(repeated_test.index, features_test.index)

    def test_preprocessor_in_pipeline_with_and_without_scaling(self):
        features_train, features_test, _, _ = self.split
        numeric_train = features_train.drop(columns="Type").to_numpy()
        numeric_test = features_test.drop(columns="Type").to_numpy()

        for scale_numeric in (True, False):
            with self.subTest(scale_numeric=scale_numeric):
                transformer = build_preprocessor(scale_numeric=scale_numeric)
                pipeline = Pipeline([("preprocessing", transformer)])
                train_transformed = pipeline.fit_transform(features_train)
                test_transformed = pipeline.transform(features_test)
                self.assertEqual(train_transformed.shape, (len(features_train), 8))
                self.assertEqual(test_transformed.shape, (len(features_test), 8))
                np.testing.assert_array_equal(test_transformed[:, :3].sum(axis=1), 1)

                if scale_numeric:
                    np.testing.assert_allclose(train_transformed[:, 3:].mean(axis=0), 0, atol=1e-10)
                    np.testing.assert_allclose(train_transformed[:, 3:].std(axis=0), 1)
                    expected_test = (numeric_test - numeric_train.mean(axis=0)) / numeric_train.std(axis=0)
                    np.testing.assert_allclose(test_transformed[:, 3:], expected_test)
                else:
                    np.testing.assert_array_equal(train_transformed[:, 3:], numeric_train)
                    np.testing.assert_array_equal(test_transformed[:, 3:], numeric_test)

    def test_unknown_type_is_encoded_as_zeros(self):
        features_train, features_test, _, _ = self.split
        unknown_type = features_test.iloc[[0]].assign(Type="unknown")
        transformer = build_preprocessor(scale_numeric=False).fit(features_train)
        transformed = transformer.transform(unknown_type)
        np.testing.assert_array_equal(transformed[0, :3], [0, 0, 0])
