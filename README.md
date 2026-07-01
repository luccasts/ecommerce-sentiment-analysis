# Modelo de Classificação de Sentimentos em Reviews de E-commerce

Projeto desenvolvido com base no **Mini-Projeto 6** do curso **Fundamentos de Linguagem Python — Do Básico a Aplicações de IA**, da [Data Science Academy](https://www.datascienceacademy.com.br/).

## Sobre o Projeto

Modelo de Machine Learning que classifica automaticamente reviews de e-commerce como **positivo** ou **negativo**, simulando um cenário em que uma empresa precisa automatizar a análise de feedback de clientes em escala — reduzindo custo, agilizando a tomada de decisão e priorizando reclamações para o time de suporte.

## Pipeline do Modelo

O projeto utiliza um pipeline de NLP + Machine Learning encapsulado com `sklearn.pipeline.Pipeline`:

1. **TF-IDF Vectorizer** — converte o texto em vetores numéricos, ponderando a importância de cada palavra
2. **StandardScaler** (`with_mean=False`) — padroniza os dados preservando a esparsidade da matriz TF-IDF
3. **Logistic Regression** — modelo de classificação final

Os hiperparâmetros foram otimizados com `GridSearchCV` (validação cruzada de 5 folds, 72 combinações testadas), variando `max_features` e `ngram_range` do TF-IDF, e `C`, `penalty`, `max_iter` da Regressão Logística.

## Resultados

| Classe | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Negativo | 0.80 | 0.81 | 0.80 | 58 |
| Positivo | 0.83 | 0.81 | 0.82 | 64 |

**Acurácia geral: 81.15%**

## Estrutura do Repositório

```
├── data/
│   └── dataset.csv                          # Dataset sintético (500 reviews)
├── models/
│   └── modelo_sentimento_dsa_v1.joblib      # Modelo treinado e serializado
├── notebook/
│   └── DSA-Python-MiniProjeto6.ipynb         # Notebook completo do projeto
└── README.md
```

## Etapas do Projeto

O notebook segue o fluxo de um projeto completo de Ciência de Dados:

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

## Tecnologias Utilizadas

- Python
- Pandas / NumPy
- Scikit-learn (TfidfVectorizer, StandardScaler, LogisticRegression, GridSearchCV)
- Matplotlib / Seaborn
- Joblib

## Como Executar

```bash
git clone <url-do-repositorio>
cd <nome-do-repositorio>

pip install -r requirements.txt

jupyter notebook notebook/DSA-Python-MiniProjeto6.ipynb
```

## Créditos

Projeto base desenvolvido como exercício do curso **Fundamentos de Linguagem Python — Do Básico a Aplicações de IA**, da [Data Science Academy](https://www.datascienceacademy.com.br/). O dataset utilizado é sintético, criado para fins didáticos.

## Autor

[Lucas Teixeira] - [LinkedIn](https://www.linkedin.com/in/lucastsilva-dev/)
