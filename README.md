# PredictMaint — Sistema Inteligente de Detecção de Falhas Industriais

## Descrição e objetivo

O PredictMaint é um projeto acadêmico da disciplina de Aprendizagem de Máquina do curso de Análise e Desenvolvimento de Sistemas. Falhas em máquinas podem interromper a produção. O objetivo é comparar três classificadores binários para identificar condições de falha a partir de seis medições operacionais e demonstrar o uso dos modelos em uma interface web local.

## Autores

Filipe Tavares e Rafael.

## Dados

O AI4I 2020 Predictive Maintenance Dataset contém dados sintéticos que representam condições industriais. A base tem 10.000 registros e 14 colunas originais. Dos registros, 339 (3,39%) têm falha. O [CSV original](data/raw/ai4i2020.csv) foi preservado.

![Distribuição das classes no dataset](reports/figures/target_distribution.png)

## Variáveis utilizadas

| Variável | Papel ou unidade |
| --- | --- |
| `Type` | Tipo de produto L, M ou H |
| `Air temperature [K]` | Temperatura do ar em kelvin |
| `Process temperature [K]` | Temperatura do processo em kelvin |
| `Rotational speed [rpm]` | Velocidade de rotação em RPM |
| `Torque [Nm]` | Torque em newton-metro |
| `Tool wear [min]` | Desgaste da ferramenta em minutos |
| `Machine failure` | Alvo binário, 0 para ausência de falha e 1 para presença de falha |

## Tecnologias

Use **Python 3.12**. Os modelos foram gerados com Python 3.12.2, scikit-learn 1.9.1 e Joblib 1.6.0. O arquivo `requirements.txt` fixa as versões das dependências diretas, incluindo Pandas, NumPy, Jupyter Notebook e Streamlit.

## Metodologia

- A inspeção e a auditoria cobrem todo o CSV. Os histogramas, as correlações, os boxplots e o gráfico de `Type` usam o treino. O conjunto de teste entra apenas na conferência da divisão e na verificação de compatibilidade do pré-processamento.
- Os identificadores `UDI` e `Product ID` e os indicadores `TWF`, `HDF`, `PWF`, `OSF` e `RNF` ficam fora das entradas. Os indicadores são usados apenas na auditoria.
- A divisão estratificada fixa 80% para treino e 20% para teste com `random_state=42`.
- A auditoria encontrou zero valores ausentes, zero linhas duplicadas e zero repetições da combinação das seis entradas. Foram observadas 27 divergências entre o alvo original e a presença de algum indicador de falha. Os registros, os valores extremos e os rótulos foram preservados.
- O `ColumnTransformer` usa one-hot encoding em `Type`. O KNN padroniza as variáveis numéricas com `StandardScaler`. Decision Tree e Random Forest usam os valores numéricos originais. Como o CSV não apresentou valores ausentes, não foi necessária imputação.

## Algoritmos e treinamento

KNN e Decision Tree são os dois algoritmos estudados em sala escolhidos para o projeto. KNN classifica por proximidade e Decision Tree aprende divisões por limiar. Random Forest é o algoritmo adicional e agrega árvores para captar relações não lineares com menor dependência de uma única árvore.

| Algoritmo | Hiperparâmetros testados | Combinações |
| --- | --- | ---: |
| KNN | K 3, 5 ou 7; distância euclidiana ou Manhattan; votação uniforme ou por distância | 12 |
| Decision Tree | Profundidade 3, 5, 10 ou sem limite; pesos padrão ou balanceados; mínimo por folha 1 ou 5 | 16 |
| Random Forest | 100 ou 200 árvores; profundidade 5, 10 ou sem limite; pesos padrão ou balanceados | 12 |

As três buscas usam os mesmos cinco folds estratificados e embaralhados com semente 42. Os pipelines ajustam o pré-processamento em cada fold, com padronização somente no KNN. Calculamos acurácia, precisão, recall, F1-score e ROC-AUC. A seleção maximiza o F1 médio de validação para equilibrar precisão e recall da classe de falha. Após 200 ajustes da validação cruzada, cada melhor pipeline é reajustado no treino completo e salvo com Joblib.

Os arquivos `*_grid_search.csv` incluem escores de treino e validação por fold. `cv_comparison.csv` apresenta médias e desvios-padrão dos modelos selecionados. `experiment_metadata.json` registra os melhores parâmetros e a configuração necessária para reproduzir a busca. [Resultados do treinamento](reports/training/)

## Resultados no conjunto de teste

Foi conferido o SHA-256 do CSV com os metadados do treino. A divisão estratificada 80/20 com semente 42 recuperou os 2.000 registros reservados, com 1.932 operações sem falha e 68 com falha. Os três pipelines Joblib receberam as seis entradas originais e usaram suas regras padrão de classificação. Acurácia, precisão, recall, F1-score, ROC-AUC e matrizes de confusão foram calculados no teste. Para ROC-AUC, foi usada a coluna de probabilidades da classe 1 identificada em `classes_`.

| Algoritmo | Acurácia | Precisão | Recall | F1-score | ROC-AUC | VN | FP | FN | VP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KNN | 0,9710 | 0,6190 | 0,3824 | 0,4727 | 0,7878 | 1.916 | 16 | 42 | 26 |
| Decision Tree | 0,9855 | 0,8197 | 0,7353 | 0,7752 | 0,8771 | 1.921 | 11 | 18 | 50 |
| Random Forest | 0,9795 | 0,7143 | 0,6618 | 0,6870 | 0,9721 | 1.914 | 18 | 23 | 45 |

![Comparação das métricas finais no conjunto de teste](reports/figures/evaluation_metrics_comparison.png)

![Matrizes de confusão dos três modelos no conjunto de teste](reports/figures/evaluation_confusion_matrices.png)

## Interpretação científica

A Decision Tree liderou em F1 na validação cruzada (0,7271) e no teste (0,7752). No teste, teve também a maior precisão e o maior recall, com 50 falhas detectadas e 18 perdidas. A Random Forest apresentou a maior ROC-AUC, indicando a melhor ordenação dos scores nessa partição. Uma previsão constante de ausência de falha teria 96,6% de acurácia (1.932/2.000) e recall de 0%.

![Curvas ROC dos três modelos no conjunto de teste](reports/figures/evaluation_roc_curves.png)

O notebook exporta as métricas completas, as matrizes de confusão e a comparação entre validação e teste. [Resultados da avaliação](reports/evaluation/)

## Interface web

Na aba **Diagnóstico**, escolha KNN, Decision Tree ou Random Forest e preencha os seis campos operacionais da tabela de variáveis. A Decision Tree é a opção inicial porque liderou em F1-score na validação cruzada e no teste. Os valores numéricos iniciais são as medianas do treino, e o tipo inicial é o mais frequente nessa partição.

Ao selecionar **Analisar condição operacional**, o pipeline apresenta a classe prevista e os scores das duas classes. Uma entrada fisicamente válida fora do intervalo observado gera um aviso, e o valor informado chega ao pipeline. As referências do treino descrevem a amostra. Os scores são estimativas do modelo, sem calibração. A aplicação tem finalidade acadêmica e não substitui avaliação técnica industrial.

A aba **Desempenho dos modelos** exibe a tabela do teste, a interpretação dos erros e os gráficos arquivados na Fase 3.

## Instalação e execução

No PowerShell, na raiz do projeto:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Abra o endereço local mostrado no terminal. Com o ambiente virtual ativado, use `python -m streamlit run app.py`. A interface usa os três pipelines Joblib em `models/`.

## Testes

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Os testes verificam pré-processamento, treinamento em amostras pequenas, reprodução das métricas, inferência com os pipelines treinados e envio do formulário do Streamlit.

## Reprodução dos notebooks

Os três notebooks foram executados e podem ser consultados no Jupyter, iniciado com `.\.venv\Scripts\python.exe -m notebook`. Para reproduzir os experimentos, execute na ordem abaixo em uma cópia de trabalho, pois os comandos atualizam os notebooks, relatórios e gráficos. O segundo comando também treina e grava os pipelines novamente. A interface e a suíte de testes funcionam com os artefatos incluídos na entrega.

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/01_exploratory_analysis.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/02_model_training.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/03_model_evaluation.ipynb
```

Se o perfil do Windows restringir a escrita dos arquivos de configuração e cache, defina estes diretórios na sessão do PowerShell antes de executar o Jupyter:

```powershell
$env:IPYTHONDIR = Join-Path $PWD '.venv\ipython'
$env:JUPYTER_CONFIG_DIR = Join-Path $PWD '.venv\jupyter-config'
$env:JUPYTER_RUNTIME_DIR = Join-Path $PWD '.venv\jupyter-runtime'
$env:MPLCONFIGDIR = Join-Path $PWD '.venv\matplotlib'
```

## Estrutura do projeto

| Caminho | Conteúdo |
| --- | --- |
| `app.py` e `src/` | Interface e módulos de pré-processamento, treinamento, avaliação e inferência |
| `data/raw/ai4i2020.csv` | Dataset original |
| `models/` | Pipelines Joblib dos três algoritmos |
| `notebooks/` | Notebooks executados das fases 1 a 3 |
| `reports/` | Resultados do treinamento, avaliação e gráficos |
| `tests/` | Suíte de testes |
| `README.md`, `requirements.txt` e `.gitignore` | Documentação e configuração |

## Limitações

A avaliação usa partições da mesma base sintética e desbalanceada. Há 27 divergências entre o alvo e os indicadores específicos. Uma falha detectada a mais entre as 68 do teste muda o recall em cerca de 1,47 ponto percentual. O projeto classifica condições observadas e tem finalidade acadêmica. Prever o momento futuro de uma falha requer outro objetivo e dados apropriados, e o uso industrial exige validação em equipamentos reais.

## Referências

- Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository. Dataset distribuído sob CC BY 4.0. [Fonte oficial](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) · [DOI 10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C) · [Licença do dataset](https://creativecommons.org/licenses/by/4.0/)
