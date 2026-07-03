# E-Commerce Sentiment Analysis

Repositório com dois projetos de classificação de sentimentos em reviews de e-commerce, desenvolvidos em sequência para mostrar a progressão entre um dataset sintético de curso e dados reais de produção.

---

## Projeto 1 — Mini-Projeto DSA (Dataset Sintético)

Desenvolvido com base no **Mini-Projeto 6** do curso **Fundamentos de Linguagem Python — Do Básico a Aplicações de IA**, da [Data Science Academy](https://www.datascienceacademy.com.br/).

### Sobre

Modelo de Machine Learning que classifica reviews de e-commerce como **positivo** ou **negativo** usando um dataset sintético de 500 registros, criado para fins didáticos.

### Pipeline

O projeto utiliza um pipeline de NLP + Machine Learning encapsulado com `sklearn.pipeline.Pipeline`:

1. **TF-IDF Vectorizer** — converte o texto em vetores numéricos, ponderando a importância de cada palavra
2. **StandardScaler** (`with_mean=False`) — padroniza os dados preservando a esparsidade da matriz TF-IDF
3. **Logistic Regression** — modelo de classificação final

Hiperparâmetros otimizados com `GridSearchCV` (5 folds, 72 combinações), variando `max_features` e `ngram_range` do TF-IDF, e `C`, `penalty`, `max_iter` da Regressão Logística.

### Resultados

| Classe | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Negativo | 0.80 | 0.81 | 0.80 | 58 |
| Positivo | 0.83 | 0.81 | 0.82 | 64 |

**Acurácia geral: 81.15%**

### Etapas

1. Definição do problema de negócio
2. Importação dos pacotes
3. Carregamento e compreensão dos dados
4. Análise Exploratória de Dados (EDA)
5. Limpeza de dados (normalização de texto, remoção de acentos e tratamento de valores ausentes)
6. Engenharia de atributos
7. Divisão em treino e teste
8. Construção e otimização do pipeline preditivo
9. Avaliação do modelo (acurácia, classification report, matriz de confusão)
10. Simulação de deploy (função de predição para novos reviews)

---

## Projeto 2 — Olist (Dados Reais)

Aplicação do mesmo pipeline em dados reais do dataset público da [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), com 99.224 reviews de clientes brasileiros.

### Sobre

O objetivo foi validar se o pipeline construído no curso se sustentaria com dados reais, entendendo os novos desafios que surgem fora de um ambiente controlado.

### Desafios dos dados reais

- 58% dos registros não tinham texto de review, apenas nota — sem texto, sem classificação possível
- Reviews positivos superavam negativos por uma margem expressiva, tornando a acurácia bruta uma métrica enganosa
- Reviews com score 3 foram removidos por serem ambíguos, o que comprometeria a fronteira de classificação binária

### Adaptações no pipeline

- Amostra de 10.000 registros para viabilizar o tempo de treino
- Remoção de linhas sem texto de review
- Exclusão de score 3 (neutros)
- Adição de `class_weight='balanced'` na Regressão Logística para compensar o desequilíbrio entre classes
- Uso de stopwords em português via NLTK

### Resultados

| Classe | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Negative | 0.79 | 0.86 | 0.83 | 287 |
| Positive | 0.94 | 0.90 | 0.92 | 654 |

**Acurácia geral: 88.95%**
**Weighted F1-Score: 0.89** (critério de sucesso definido: >= 0.80)

### Matriz de Confusão

![Confusion Matrix](assets/confusion_matrix_olist.webp)

---

## Estrutura do Repositório

```
├── assets/
│   └── confusion_matrix_olist.png         # Matriz de confusão do projeto Olist
├── data/
│   └── dataset.csv                        # Dataset sintético (500 reviews)
├── models/
│   ├── modelo_sentimento_dsa_v1.joblib    # Modelo treinado no projeto DSA
│   └── sentiment_model_v1.joblib          # Modelo treinado no projeto Olist
├── notebook/
│   ├── DSA-Python-MiniProjeto6.ipynb      # Notebook do projeto DSA
│   └── sentiment_analysis_olist.ipynb     # Notebook do projeto Olist
├── requirements.txt
└── README.md
```

> Os dados originais da Olist não estão incluídos no repositório. O dataset está disponível publicamente no [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

---

## Tecnologias Utilizadas

- Python
- Pandas / NumPy
- Scikit-learn (TfidfVectorizer, StandardScaler, LogisticRegression, GridSearchCV, Pipeline)
- NLTK
- Matplotlib / Seaborn
- Joblib

---

## Como Executar

```bash
git clone https://github.com/luccasts/ecommerce-sentiment-analysis
cd ecommerce-sentiment-analysis

pip install -r requirements.txt

# Projeto DSA
jupyter notebook notebook/DSA-Python-MiniProjeto6.ipynb

# Projeto Olist (requer o dataset do Kaggle em data/)
jupyter notebook notebook/sentiment_analysis_olist.ipynb
```

---

## Créditos

Projeto 1 desenvolvido como exercício do curso **Fundamentos de Linguagem Python — Do Básico a Aplicações de IA**, da [Data Science Academy](https://www.datascienceacademy.com.br/).

Projeto 2 utiliza o dataset público da Olist, disponível no [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

---

## Autor

Lucas Teixeira — [LinkedIn](https://www.linkedin.com/in/lucastsilva-dev/)