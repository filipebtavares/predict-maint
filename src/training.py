"""Pipelines e experimentos de validação cruzada do PredictMaint."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import DATA_PATH, build_preprocessor

SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
    "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
    "roc_auc": "roc_auc",
}
MODEL_NAMES = {"knn": "KNN", "decision_tree": "Decision Tree", "random_forest": "Random Forest"}


def build_experiments() -> dict[str, tuple[Pipeline, dict]]:
    """Cria os três pipelines e as grades de parâmetros, ainda sem ajuste."""
    configurations = {
        "knn": (
            KNeighborsClassifier(n_jobs=1),
            {"n_neighbors": [3, 5, 7], "metric": ["euclidean", "manhattan"],
             "weights": ["uniform", "distance"]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=42),
            {"max_depth": [3, 5, 10, None], "class_weight": [None, "balanced"],
             "min_samples_leaf": [1, 5]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=42, n_jobs=1),
            {"n_estimators": [100, 200], "max_depth": [5, 10, None],
             "class_weight": [None, "balanced"]},
        ),
    }
    return {
        name: (
            Pipeline([
                ("preprocessing", build_preprocessor(scale_numeric=name == "knn")),
                ("model", estimator),
            ]),
            {f"model__{parameter}": values for parameter, values in grid.items()},
        )
        for name, (estimator, grid) in configurations.items()
    }


def run_searches(features_train: pd.DataFrame, target_train: pd.Series) -> dict[str, GridSearchCV]:
    """Busca hiperparâmetros nos mesmos folds e reajusta cada melhor pipeline."""
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                 .split(features_train, target_train))
    searches = {}
    for name, (pipeline, grid) in build_experiments().items():
        search = GridSearchCV(
            pipeline, grid, scoring=SCORING, refit="f1", cv=folds,
            return_train_score=True, n_jobs=2, error_score="raise",
        )
        with joblib.parallel_config(backend="threading"):
            search.fit(features_train, target_train)
        searches[name] = search
    return searches


def save_pipeline(pipeline: Pipeline, path: Path) -> Pipeline:
    """Serializa o pipeline completo e recarrega o arquivo local."""
    joblib.dump(pipeline, path)
    return joblib.load(path)


def save_results(
    searches: dict[str, GridSearchCV], output_dir: Path, features_train: pd.DataFrame,
    target_train: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exporta resultados por combinação, resumo por modelo e metadados."""
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison = []
    results = []
    best_parameters = {}
    for name, search in searches.items():
        table = pd.DataFrame(search.cv_results_)
        # As chaves do sklearn usam "test" para o fold de validação.
        table = table.rename(columns=lambda column: column.replace("_test_", "_validation_"))
        table.insert(0, "algorithm", MODEL_NAMES[name])
        table.to_csv(output_dir / f"{name}_grid_search.csv", index=False)
        results.append(table)
        best = table.iloc[search.best_index_]
        metrics = {"algorithm": MODEL_NAMES[name], "mean_fit_time_s": best["mean_fit_time"]}
        for metric in SCORING:
            for statistic in ("mean", "std"):
                key = f"{statistic}_validation_{metric}"
                metrics[key] = best[key]
        comparison.append(metrics)
        best_parameters[name] = {
            key.removeprefix("model__"): value for key, value in search.best_params_.items()
        }

    summary = pd.DataFrame(comparison).sort_values("mean_validation_f1", ascending=False)
    summary.to_csv(output_dir / "cv_comparison.csv", index=False)
    metadata = {
        "best_parameters": best_parameters,
        "dataset_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "features": list(features_train.columns),
        "training_records": len(features_train),
        "training_failures": int(target_train.sum()),
        "split": {"test_size": 0.2, "random_state": 42, "stratified": True},
        "cv": {"n_splits": 5, "shuffle": True, "random_state": 42, "stratified": True},
        "scoring": list(SCORING),
        "refit": "f1",
        "positive_class": 1,
        "return_train_score": True,
        "grid_jobs": 2,
        "parallel_backend": "threading",
        "combinations": {name: len(search.cv_results_["params"]) for name, search in searches.items()},
        "python": platform.python_version(),
        "versions": {
            package: version(package)
            for package in ("numpy", "pandas", "scikit-learn", "joblib", "matplotlib", "seaborn")
        },
    }
    (output_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary, pd.concat(results, ignore_index=True)
