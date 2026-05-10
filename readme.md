# 🧠 ML-Odyssey: Scikit-Learn Learning Journey

> A hands-on, code-first exploration of Scikit-Learn — from core estimators to rule-based machine learning — built through deliberate practice and experimentation.

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.x-013243?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-11557C?style=flat-square&logo=matplotlib&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised%20%7C%20Unsupervised-blueviolet?style=flat-square)
![Notebooks](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=flat-square&logo=jupyter&logoColor=white)

---

## 📌 Overview

This repository documents my structured learning journey through the Scikit-Learn ecosystem. Each notebook was written hands-on while following a five-part tutorial series — translating concepts into runnable code, experimenting with parameters, and building intuition around the core ML workflow.

The focus was not just on making models work, but on understanding **why** they work: how preprocessing transforms data, how evaluation metrics shape model decisions, how ensembles aggregate weak learners, and how human knowledge can be embedded directly into ML pipelines.

---

## 📁 Repository Structure

```
scikit-learn-learning-journey/
│
├── 01_scikit_learn_basics.ipynb          # Core API: estimators, fit, predict
├── 02_preprocessing_and_pipelines.ipynb  # Scalers, transformers, pipeline design
├── 03_model_metrics_and_evaluation.ipynb # Precision, recall, custom scoring, anomaly detection
├── 04_meta_estimators_and_ensembles.ipynb # VotingClassifier, GridSearchCV, threshold tuning
├── 05_human_learn_and_rule_based_ml.ipynb # Rule-based ML, FunctionClassifier, human-in-the-loop
│
├── my_dataset/                           # Local datasets used across notebooks
│   ├── drawndata1.csv
│   └── drawndata2.csv
│
├── requirements.txt
└── README.md
```

---

## 🗺️ Learning Path

### `01` — Scikit-Learn Basics
> *Getting familiar with the estimator API*

- Loading standard datasets (Boston Housing, Penguins)
- Training regressors: `LinearRegression`, `KNeighborsRegressor`
- Core Scikit-Learn workflow: `.fit()` → `.predict()` → evaluate
- Building a first `Pipeline` with `StandardScaler` + `KNeighborsRegressor`
- Visualising predictions with `matplotlib`

---

### `02` — Preprocessing & Pipelines
> *Making data pipeline-ready*

- Applying `StandardScaler` and `QuantileTransformer` and understanding their effect on decision boundaries
- Building reusable `Pipeline` objects for clean, leak-free workflows
- `PolynomialFeatures` for non-linear feature engineering
- `OneHotEncoder` for categorical variables
- NumPy `reshape` patterns for compatibility with Scikit-Learn's API
- Comparing transformed vs raw feature spaces visually

---

### `03` — Model Metrics & Evaluation
> *Evaluating models beyond accuracy*

- Working with a real fraud detection dataset (`creditcard.csv`)
- Deep-dive into `precision_score`, `recall_score`, and accuracy trade-offs
- Building custom scorers with `make_scorer`
- Tuning `class_weight` via `GridSearchCV` to balance precision vs recall
- Visualising the precision–recall curve and selecting optimal thresholds
- Introduction to anomaly detection with `IsolationForest`

---

### `04` — Meta Estimators & Ensembles
> *Combining and optimising models*

- `VotingClassifier` for soft-voting ensemble learning
- Combining `LogisticRegression`, `KNeighborsClassifier`, and `DecisionTreeClassifier`
- Meta estimator pattern: wrapping estimators with additional behaviour
- `Thresholder` from `scikit-lego` for post-hoc threshold optimisation
- `GridSearchCV` over full pipelines for end-to-end hyperparameter search
- Cross-validation strategies and `n_jobs=-1` for parallel execution

---

### `05` — Human Learn & Rule-Based ML
> *Encoding domain knowledge as first-class ML components*

- `hulearn` library: turning business rules into Scikit-Learn compatible estimators
- `FunctionClassifier`: wrapping Python functions as classifiers
- Grid-searching over rule parameters (e.g. fare thresholds on the Titanic dataset)
- `InteractiveCharts` for visually drawing decision regions
- Human-in-the-loop ML: combining expert intuition with data-driven optimisation
- `scikit-lego` concepts for extending the Scikit-Learn API

---

## 🛠️ Libraries & Tools

| Library | Purpose |
|---|---|
| `scikit-learn` | Core ML library — estimators, pipelines, metrics, model selection |
| `pandas` | Data loading, wrangling, and results analysis |
| `numpy` | Numerical operations and array manipulation |
| `matplotlib` | Data and results visualisation |
| `scikit-lego` | Extended Scikit-Learn components (`Thresholder`, meta estimators) |
| `hulearn` | Human-in-the-loop, rule-based, and interactive ML |

---

## 📊 Datasets Used

| Dataset | Source | Used In |
|---|---|---|
| `creditcard.csv` | Kaggle (Credit Card Fraud Detection) | Notebook 03 |
| `drawndata1.csv` / `drawndata2.csv` | Custom drawn via `hulearn` | Notebooks 02, 05 |
| Titanic | `hulearn.datasets` | Notebook 05 |
| Penguins | `seaborn` / Scikit-Learn compatible | Notebook 01 |
| Synthetic | `make_classification`, `make_blobs` | Notebooks 01, 04 |

---

## 💡 Key Concepts Practised

- **Preprocessing pipelines** — building leak-free, reusable `Pipeline` chains with scalers and transformers
- **Model evaluation** — going beyond accuracy with precision, recall, and custom scoring functions
- **Anomaly detection** — `IsolationForest` and threshold tuning for imbalanced datasets
- **Ensemble learning** — combining models with `VotingClassifier` and soft-voting strategies
- **Hyperparameter tuning** — `GridSearchCV` over pipelines with multiple scoring metrics
- **Meta estimators** — wrapping and extending base estimators with additional logic
- **Threshold optimisation** — post-training threshold tuning to meet business constraints
- **Human-in-the-loop ML** — encoding expert rules as Scikit-Learn compatible classifiers
- **Rule-based machine learning** — `FunctionClassifier` and grid-searching over rule parameters

---

## 🧩 Skills Demonstrated

- Designing and deploying end-to-end `sklearn` pipelines
- Writing custom scoring functions compatible with `GridSearchCV`
- Handling real-world class imbalance in a fraud detection context
- Thinking critically about precision–recall trade-offs in production settings
- Extending the Scikit-Learn API with `scikit-lego` and `hulearn`
- Clean, well-documented Jupyter notebooks for reproducibility

---

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/syedrafayme143/scikit-learn-learning-journey.git
cd scikit-learn-learning-journey

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook
```

---

## 📝 Notes

- Notebooks are numbered and designed to be followed in order; each builds on concepts introduced in the previous one.
- The `creditcard.csv` dataset is not included due to size — download it from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project root.
- Some cells may reference deprecated dataset loaders (e.g. `load_boston`) — these are preserved as learning artefacts and can be swapped for modern equivalents.

---

*Built as a learning-by-doing journey. Every line of code in this repository was written, run, and debugged by hand.*
