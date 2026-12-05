"""Avaliação dos pipelines treinados no conjunto de teste reservado."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.prediction import load_pipeline

from src.preprocessing import DATA_PATH, load_data, prepare_features_and_target, split_data
from src.training import MODEL_NAMES

CLASS_LABELS = (0, 1)
POSITIVE_CLASS = 1
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def recover_test_set(
    metadata_path: Path, dataset_path: Path = DATA_PATH
) -> tuple[pd.DataFrame, pd.Series]:
    """Confere os metadados do treino e reproduz a divisão do CSV original."""
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    if dataset_hash != metadata["dataset_sha256"]:
        raise ValueError("O SHA-256 do CSV diverge dos metadados de treinamento.")
    if metadata["split"] != {"test_size": 0.2, "random_state": 42, "stratified": True}:
        raise ValueError("A estratégia de divisão diverge dos metadados de treinamento.")
    if metadata["positive_class"] != POSITIVE_CLASS:
        raise ValueError("A classe positiva diverge dos metadados de treinamento.")

    features, target = prepare_features_and_target(load_data(dataset_path))
    if list(features.columns) != metadata["features"]:
        raise ValueError("As entradas divergem dos metadados de treinamento.")
    features_train, features_test, target_train, target_test = split_data(features, target)
    if (len(features_train), int(target_train.sum())) != (
        metadata["training_records"], metadata["training_failures"]
    ):
        raise ValueError("A partição de treino reproduzida diverge dos metadados.")
    if target_test.value_counts().to_dict() != {0: 1932, 1: 68}:
        raise ValueError("O conjunto de teste não contém a distribuição esperada.")
    if not features_train.index.intersection(features_test.index).empty:
        raise ValueError("As partições de treino e teste compartilham registros.")
    return features_test, target_test


def load_pipelines(model_dir: Path) -> dict[str, Pipeline]:
    """Carrega os três pipelines Joblib produzidos no treinamento local."""
    return {
        label: load_pipeline(name, model_dir)
        for name, label in MODEL_NAMES.items()
    }


def predict_with_scores(
    pipeline: Pipeline, features: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Retorna as classes pela regra padrão e os scores da classe de falha."""
    positive_index = list(pipeline.classes_).index(POSITIVE_CLASS)
    return pipeline.predict(features), pipeline.predict_proba(features)[:, positive_index]


def evaluate_predictions(
    target: pd.Series, predictions: np.ndarray, scores: np.ndarray
) -> tuple[dict[str, float | int], np.ndarray]:
    """Calcula as métricas solicitadas e a matriz com linhas reais e colunas previstas."""
    matrix = confusion_matrix(target, predictions, labels=CLASS_LABELS)
    tn, fp, fn, tp = map(int, matrix.ravel())
    if (tn + fp, fn + tp) != (int((target == 0).sum()), int((target == 1).sum())):
        raise ValueError("As predições devem usar somente as classes 0 e 1.")
    metrics = {
        "accuracy": accuracy_score(target, predictions),
        "precision": precision_score(target, predictions, pos_label=POSITIVE_CLASS, zero_division=0),
        "recall": recall_score(target, predictions, pos_label=POSITIVE_CLASS, zero_division=0),
        "f1": f1_score(target, predictions, pos_label=POSITIVE_CLASS, zero_division=0),
        "roc_auc": roc_auc_score(target, scores),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    return metrics, matrix


def compare_validation_to_test(test_metrics: pd.DataFrame, validation_path: Path) -> pd.DataFrame:
    """Compara cada métrica de teste com a média e o desvio-padrão dos folds."""
    validation = pd.read_csv(validation_path, float_precision="round_trip")
    if set(test_metrics["algorithm"]) != set(validation["algorithm"]):
        raise ValueError("Os algoritmos nas tabelas de validação e teste devem coincidir.")
    merged = test_metrics.merge(validation, on="algorithm", validate="one_to_one")
    rows = []
    for result in merged.to_dict("records"):
        for metric in METRICS:
            validation_mean = result[f"mean_validation_{metric}"]
            rows.append({
                "algorithm": result["algorithm"],
                "metric": metric,
                "validation_mean": validation_mean,
                "validation_std": result[f"std_validation_{metric}"],
                "test": result[metric],
                "test_minus_validation": result[metric] - validation_mean,
            })
    return pd.DataFrame(rows)


def save_results(
    output_dir: Path, test_metrics: pd.DataFrame, matrices: dict[str, np.ndarray],
    comparison: pd.DataFrame,
) -> None:
    """Salva as duas tabelas sem arredondamento e as matrizes em JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    test_metrics.to_csv(output_dir / "test_comparison.csv", index=False)
    comparison.to_csv(output_dir / "validation_test_comparison.csv", index=False)
    matrices_data = {
        "labels": CLASS_LABELS,
        "rows": "actual",
        "columns": "predicted",
        "matrices": {name: matrix.tolist() for name, matrix in matrices.items()},
    }
    (output_dir / "confusion_matrices.json").write_text(
        json.dumps(matrices_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
