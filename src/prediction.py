"""Inferência com os pipelines já treinados do PredictMaint."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    FEATURE_COLUMNS, NUMERIC_COLUMNS, load_data, prepare_features_and_target, split_data,
)
from src.training import MODEL_NAMES

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
PRODUCT_TYPES = {"L": "Baixa qualidade", "M": "Média qualidade", "H": "Alta qualidade"}
FIELD_LABELS = dict(zip(NUMERIC_COLUMNS, (
    "Temperatura do ar (K)", "Temperatura do processo (K)", "Velocidade de rotação (RPM)",
    "Torque (Nm)", "Desgaste da ferramenta (min)",
)))


@dataclass(frozen=True)
class Prediction:
    algorithm: str
    predicted_class: int
    no_failure_score: float
    failure_score: float


def load_pipeline(algorithm: str, model_dir: Path = MODEL_DIR) -> Pipeline:
    """Carrega o arquivo local correspondente ao identificador selecionado."""
    if algorithm not in MODEL_NAMES:
        raise ValueError("Selecione um dos algoritmos disponíveis.")
    return joblib.load(model_dir / f"{algorithm}.joblib")


def training_reference() -> tuple[str, pd.DataFrame]:
    """Recupera a categoria mais comum e as referências numéricas do treino."""
    features, target = prepare_features_and_target(load_data())
    train, _, _, _ = split_data(features, target)
    return train["Type"].mode().iloc[0], train[list(NUMERIC_COLUMNS)].agg(["min", "median", "max"])


def build_input(values: Mapping[str, object]) -> pd.DataFrame:
    """Valida a entrada e mantém os nomes e a ordem das seis features."""
    if any(column not in values or values[column] is None for column in FEATURE_COLUMNS):
        raise ValueError("Preencha todos os seis campos do formulário.")
    product_type = values["Type"]
    if not isinstance(product_type, str) or product_type not in PRODUCT_TYPES:
        raise ValueError("Selecione o tipo de produto L, M ou H.")
    for column in NUMERIC_COLUMNS:
        value = values[column]
        label = FIELD_LABELS[column]
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"{label} deve ser um número finito.")
        if column in NUMERIC_COLUMNS[:2]:
            if value <= 0:
                raise ValueError(f"{label} deve ser maior que zero kelvin.")
        elif value < 0:
            raise ValueError(f"{label} deve ser maior ou igual a zero.")

    return pd.DataFrame([{column: values[column] for column in FEATURE_COLUMNS}])


def predict_condition(algorithm: str, pipeline: Pipeline, features: pd.DataFrame) -> Prediction:
    """Usa a classe prevista pelo pipeline e identifica ambos os scores em classes_."""
    classes = list(pipeline.classes_)
    predicted_class = int(pipeline.predict(features)[0])
    scores = pipeline.predict_proba(features)[0]
    return Prediction(
        MODEL_NAMES[algorithm], predicted_class,
        float(scores[classes.index(0)]), float(scores[classes.index(1)]),
    )
