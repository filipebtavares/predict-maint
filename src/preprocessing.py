"""Seleção de variáveis, divisão e pré-processamento do PredictMaint."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "ai4i2020.csv"
TARGET_COLUMN = "Machine failure"
CATEGORICAL_COLUMNS = ("Type",)
NUMERIC_COLUMNS = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)
FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Carrega o CSV original e verifica se as colunas obrigatórias existem."""
    data = pd.read_csv(Path(path))
    validate_columns(data)
    return data


def validate_columns(data: pd.DataFrame) -> None:
    """Informa quais colunas de entrada ou alvo estão ausentes."""
    required_columns = (*FEATURE_COLUMNS, TARGET_COLUMN)
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes: {', '.join(missing_columns)}")


def prepare_features_and_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Seleciona as entradas operacionais e devolve o alvo em separado."""
    validate_columns(data)
    return data.loc[:, list(FEATURE_COLUMNS)].copy(), data[TARGET_COLUMN].copy()


def split_data(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide os dados em 80% de treino e 20% de teste com estratificação."""
    features_train, features_test, target_train, target_test = train_test_split(
        features, target, test_size=0.20, random_state=42, stratify=target
    )
    return features_train, features_test, target_train, target_test


def build_preprocessor(*, scale_numeric: bool) -> ColumnTransformer:
    """Monta o transformador sem ajustá-lo, com escala numérica opcional."""
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            (
                "type",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_COLUMNS),
            ),
            ("numeric", numeric_transformer, list(NUMERIC_COLUMNS)),
        ]
    )
