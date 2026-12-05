"""Interface web local do PredictMaint."""

import json
import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from src.prediction import (
    FIELD_LABELS, PRODUCT_TYPES, build_input, load_pipeline, predict_condition, training_reference,
)

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports" / "evaluation"
FIGURES = ROOT / "reports" / "figures"
ALGORITHMS = {
    "decision_tree": "Decision Tree (Árvore de Decisão)",
    "knn": "K-Nearest Neighbors (KNN)",
    "random_forest": "Random Forest",
}
METRICS = {
    "accuracy": "Acurácia", "precision": "Precisão", "recall": "Recall",
    "f1": "F1-score", "roc_auc": "ROC-AUC",
}
CHARTS = {
    "evaluation_confusion_matrices.png": "Matrizes de confusão no teste",
    "evaluation_roc_curves.png": "Curvas ROC no teste",
    "evaluation_metrics_comparison.png": "Comparação das métricas no teste",
    "evaluation_validation_test_comparison.png": "F1-score na validação cruzada e no teste",
}
LOGGER = logging.getLogger(__name__)

cached_pipeline = st.cache_resource(show_spinner=False)(load_pipeline)
cached_reference = st.cache_data(show_spinner=False)(training_reference)
read_metrics = st.cache_data(show_spinner=False)(pd.read_csv)


@st.cache_data(show_spinner=False)
def read_matrices() -> dict:
    return json.loads((REPORTS / "confusion_matrices.json").read_text(encoding="utf-8"))["matrices"]


def percentage(value: float) -> str:
    return f"{value:.2%}".replace(".", ",")


def show_diagnosis() -> None:
    st.write("Simule uma operação industrial com seis medições e consulte a classificação do modelo.")
    try:
        default_type, reference = cached_reference()
    except (OSError, ValueError):
        st.error("As referências do treino estão indisponíveis. Verifique o CSV original em data/raw/.")
        return

    form_column, result_column = st.columns([3, 2], gap="large")
    with form_column:
        with st.form("diagnosis"):
            algorithm = st.selectbox("Algoritmo", list(ALGORITHMS), format_func=ALGORITHMS.get)
            st.caption("A Decision Tree é a opção inicial pelo maior F1-score na validação cruzada, confirmado no teste.")
            left, right = st.columns(2)
            with left:
                product_type = st.selectbox(
                    "Tipo de produto", list(PRODUCT_TYPES), index=list(PRODUCT_TYPES).index(default_type),
                    format_func=lambda value: f"{value} — {PRODUCT_TYPES[value]}",
                )
            values = {"Type": product_type}
            for index, (column, label) in enumerate(FIELD_LABELS.items()):
                low, median, high = reference[column]
                with (right if index % 2 == 0 else left):
                    values[column] = st.number_input(
                        label, value=float(median), step=0.1, format="%.2f", key=column,
                        help=f"Intervalo observado no treino: {low:g} a {high:g}.",
                    )
            submit = st.form_submit_button("Analisar condição operacional", type="primary", width="stretch")
    with result_column:
        st.subheader("Resultado da classificação")
        if not submit:
            st.info("Preencha os campos e envie o formulário para obter a classificação.")
            return
        try:
            features = build_input(values)
        except ValueError as error:
            st.error(str(error))
            return

        outside = [
            label for column, label in FIELD_LABELS.items()
            if not reference.at["min", column] <= features.at[0, column] <= reference.at["max", column]
        ]
        if outside:
            st.warning(
                "Entradas fora dos intervalos observados no treino: " + ", ".join(outside)
                + ". Esses intervalos descrevem os dados de treino."
            )
        try:
            pipeline = cached_pipeline(algorithm)
        except FileNotFoundError:
            st.error("O arquivo do modelo selecionado está ausente. Verifique a pasta models/.")
            return
        except Exception:
            LOGGER.exception("Falha ao carregar o pipeline %s", algorithm)
            st.error("Não foi possível carregar o modelo selecionado. Verifique o arquivo Joblib e as dependências.")
            return
        try:
            result = predict_condition(algorithm, pipeline, features)
        except Exception:
            LOGGER.exception("Falha ao usar o pipeline %s", algorithm)
            st.error("O modelo não conseguiu analisar os dados informados.")
            return

        st.write(f"**Algoritmo:** {ALGORITHMS[algorithm]}")
        if result.predicted_class == 0:
            st.success("Ausência de falha prevista")
        else:
            st.warning("Presença de falha prevista")
        left, right = st.columns(2)
        left.metric("Sem falha (0)", percentage(result.no_failure_score))
        right.metric("Com falha (1)", percentage(result.failure_score))
        st.caption("Os scores são estimativas produzidas pelo modelo. O resultado é acadêmico e não substitui uma avaliação técnica industrial.")


def show_performance() -> None:
    st.subheader("Métricas no conjunto de teste")
    try:
        metrics = read_metrics(REPORTS / "test_comparison.csv").set_index("algorithm")
        table = metrics[list(METRICS)].rename(columns=METRICS)
        st.dataframe(table.map(percentage), width="stretch")
        leader = metrics["f1"].idxmax()
        auc_leader = metrics["roc_auc"].idxmax()
        st.write(
            f"A **{leader}** liderou em F1-score ({percentage(metrics.at[leader, 'f1'])}), "
            f"com precisão de {percentage(metrics.at[leader, 'precision'])}, "
            f"recall de {percentage(metrics.at[leader, 'recall'])} "
            f"e acurácia de {percentage(metrics.at[leader, 'accuracy'])}. "
            f"A **{auc_leader}** teve a maior ROC-AUC ({percentage(metrics.at[auc_leader, 'roc_auc'])})."
        )
    except (OSError, KeyError, ValueError):
        st.error("Não foi possível ler o CSV de métricas de teste em reports/evaluation/.")

    try:
        (normal, alarms), (missed, detected) = read_matrices()["KNN"]
        accuracy = percentage((normal + alarms) / (normal + alarms + missed + detected))
        st.write(
            f"O KNN detectou **{detected} de {detected + missed} falhas**. "
            f"Prever sempre ausência de falha daria {accuracy} de acurácia e recall de 0%. "
            "O desbalanceamento torna a acurácia insuficiente para avaliar a detecção de falhas."
        )
    except (OSError, KeyError, ValueError, TypeError, ZeroDivisionError):
        st.warning("As contagens das matrizes de confusão estão indisponíveis.")

    try:
        comparison = read_metrics(REPORTS / "validation_test_comparison.csv")
        validation_f1 = comparison.loc[comparison["metric"].eq("f1")]
        previous = validation_f1.loc[validation_f1["validation_mean"].idxmax()]
        st.caption(
            f"A {previous['algorithm']} liderou na validação cruzada com F1 médio de "
            f"{percentage(previous['validation_mean'])} e obteve "
            f"{percentage(previous['test'])} no teste."
        )
    except (OSError, KeyError, ValueError):
        st.warning("A tabela de comparação entre validação cruzada e teste está indisponível.")

    for filename, label in CHARTS.items():
        try:
            image = (FIGURES / filename).read_bytes()
            st.image(image, caption=label, alt=label, width="stretch")
        except OSError:
            st.warning(f"Gráfico indisponível — {label}.")
    st.caption(
        "Os modelos foram avaliados em partições da mesma base sintética e desbalanceada, "
        "com poucos exemplos de falha e divergências entre alguns rótulos e indicadores. "
        "O projeto classifica condições observadas e ainda requer validação em equipamentos reais."
    )


st.set_page_config(page_title="PredictMaint", layout="wide")
st.title("PredictMaint — Sistema Inteligente de Detecção de Falhas Industriais")
diagnosis_tab, performance_tab = st.tabs(["Diagnóstico", "Desempenho dos modelos"])
with diagnosis_tab:
    show_diagnosis()
with performance_tab:
    show_performance()
