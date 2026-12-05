import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from streamlit import image as streamlit_image
from streamlit.testing.v1 import AppTest

from src.prediction import build_input, load_pipeline, predict_condition
from src.preprocessing import (
    FEATURE_COLUMNS, NUMERIC_COLUMNS, load_data, prepare_features_and_target, split_data,
)
from src.training import MODEL_NAMES


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        features, target = prepare_features_and_target(load_data())
        train, _, _, _ = split_data(features, target)
        cls.examples = train.loc[[4058, 4536]]
        cls.values = cls.examples.iloc[0].to_dict()

    def test_input_has_original_fields_in_order(self):
        values = dict(reversed(list(self.values.items())))
        frame = build_input(values)
        self.assertEqual(list(frame.columns), list(FEATURE_COLUMNS))
        self.assertEqual(frame.iloc[0].to_dict(), self.values)

    def test_invalid_inputs(self):
        for invalid in (
            {"Type": "X"}, {"Type": None}, {NUMERIC_COLUMNS[0]: float("nan")},
            {NUMERIC_COLUMNS[1]: 0}, {NUMERIC_COLUMNS[2]: -1},
            {NUMERIC_COLUMNS[3]: float("inf")}, {NUMERIC_COLUMNS[4]: "10"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                build_input(self.values | invalid)
        incomplete = self.values.copy()
        del incomplete["Type"]
        with self.assertRaises(ValueError):
            build_input(incomplete)

    def test_score_positions_are_read_from_classes(self):
        pipeline = Mock()
        pipeline.classes_ = np.array([1, 0])
        pipeline.predict.return_value = np.array([1])
        pipeline.predict_proba.return_value = np.array([[0.4, 0.6]])
        result = predict_condition("knn", pipeline, build_input(self.values))
        self.assertEqual(result.predicted_class, 1)
        self.assertEqual((result.no_failure_score, result.failure_score), (0.6, 0.4))

    def test_pipeline_paths_and_existing_models(self):
        with self.assertRaises(ValueError):
            load_pipeline("unknown")
        with TemporaryDirectory() as directory, self.assertRaises(FileNotFoundError):
            load_pipeline("knn", Path(directory))

        for algorithm, name in MODEL_NAMES.items():
            with self.subTest(algorithm=algorithm):
                pipeline = load_pipeline(algorithm)
                self.assertEqual(list(pipeline.feature_names_in_), list(FEATURE_COLUMNS))
                features = build_input(self.values)
                result = predict_condition(algorithm, pipeline, features)
                self.assertEqual(result.algorithm, name)
                self.assertEqual(result.predicted_class, pipeline.predict(features)[0])
                self.assertIn(result.predicted_class, (0, 1))
                self.assertTrue(0 <= result.no_failure_score <= 1)
                self.assertTrue(0 <= result.failure_score <= 1)
                self.assertAlmostEqual(result.no_failure_score + result.failure_score, 1)

    def test_streamlit_tabs_and_form_submission(self):
        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root / "app.py")).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual([tab.label for tab in app.tabs], ["Diagnóstico", "Desempenho dos modelos"])
        self.assertEqual(app.selectbox[0].value, "decision_tree")
        self.assertEqual(len(app.number_input), 5)
        self.assertEqual(app.dataframe[0].value.shape, (3, 5))
        self.assertEqual(len(app.image), 4)

        for index, (_, row) in enumerate(self.examples.iterrows()):
            app.selectbox[1].select(row["Type"])
            for column in NUMERIC_COLUMNS:
                app.number_input(key=column).set_value(float(row[column]))
            app.button[0].click().run(timeout=30)
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.metric), 2)
            if index == 0:
                self.assertEqual(app.success[0].value, "Ausência de falha prevista")
            else:
                self.assertEqual(app.warning[0].value, "Presença de falha prevista")

        app.number_input(key=NUMERIC_COLUMNS[2]).set_value(-1.0)
        app.button[0].click().run(timeout=30)
        self.assertTrue(app.error)
        self.assertFalse(app.metric)

        app.number_input(key=NUMERIC_COLUMNS[2]).set_value(3000.0)
        for algorithm in ("knn", "random_forest"):
            app.selectbox[0].select(algorithm)
            app.button[0].click().run(timeout=30)
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.metric), 2)
            self.assertIn("fora dos intervalos", app.warning[0].value)

    def test_streamlit_keeps_other_charts_if_one_is_corrupt(self):
        root = Path(__file__).resolve().parents[1]

        def render_chart(image, *, caption, **kwargs):
            if caption == "Curvas ROC no teste":
                image = b"invalid PNG"
            return streamlit_image(image, caption=caption, **kwargs)

        with patch("streamlit.image", side_effect=render_chart):
            app = AppTest.from_file(str(root / "app.py")).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.image), 3)
        self.assertIn("Curvas ROC", app.warning[0].value)
