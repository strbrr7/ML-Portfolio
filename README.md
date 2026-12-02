# Machine Learning 

**Data Analyst / Junior Data Scientist** 

This repository consolidates end-to-end coursework and applied ML projects: from descriptive statistics and exploratory analysis to supervised learning, gradient boosting, imbalanced classification, and customer clustering. The work emphasizes clean preprocessing, reproducible pipelines, model evaluation, and business-oriented interpretation of results.

---

## Featured Project

**[Regression with scikit-learn: House Prices and Stock Prices](./06_Regression_House_and_Stock_Prices/Portfolio_Regression_Voinalovych.ipynb)**  
Linear, Ridge, Polynomial and Polynomial + Ridge models on two tasks: Boston Housing (nonlinear, best model R² 0.82) and Google stock prices (almost linear, R² 0.97, MAPE 0.6%). Hyperparameters tuned with `GridSearchCV`, `KFold` for tabular data and `TimeSeriesSplit` for the time series, plus learning curves and overfitting analysis.

---

## Tech Stack

Python
Pandas
NumPy
Scikit--Learn
Matplotlib
Seaborn
XGBoost
Statistics  
Linear Algebra

Additional tools used across notebooks: **LightGBM**, **Hyperopt**, **imbalanced-learn**, **statsmodels**, **SymPy**, **SciPy**, **Plotly**.

---

## Repository Structure

```text
├── 01_EDA_and_Statistics/
├── 02_Math_Foundations/
├── 03_Linear_and_Logistic_Regression/
├── 04_Tree_Based_Models_and_Boosting/
├── 05_Advanced_ML_and_Clustering/
├── 06_Regression_House_and_Stock_Prices/
├── 07_Bank_Marketing_Classification/
├── process_bank_churn.py          # Shared preprocessing for bank churn experiments
├── kaggle_1.png / kaggle3.png / kaggle_leader.png
└── README.md
```

---

## Project Overview

### 01 — EDA and Statistics

**Business Goal & Context**  
Build a solid analytical foundation for data-driven decisions: summarize retail purchase behavior, explore credit risk application data (`application_data`), and validate assumptions with formal hypothesis tests (e.g., student performance / treatment effects).

**Applied Methods & Algorithms**

- Descriptive statistics from scratch and with NumPy (mean, median, variance, standard deviation, summation notation)
- Exploratory Data Analysis: distributions, missing values, correlations, visual profiling with Matplotlib & Seaborn
- Inferential statistics: one-sample and two-sample **Z-tests**, **t-tests** (statsmodels / SciPy), p-value interpretation at α = 0.05

**Notebooks**


| Notebook                                  | Focus                       |
| ----------------------------------------- | --------------------------- |
| `HW_1_1_Основи_статистики.ipynb`          | Core descriptive statistics |
| `HW_1_2_Credit_EDA.ipynb`                 | Credit risk dataset EDA     |
| `MY_HW_2_1_Тестування_стат_гіпотез.ipynb` | Hypothesis testing (Z / t)  |


---

### 02 — Math Foundations

**Business Goal & Context**  
Establish the mathematical literacy required for modern ML: vectors/matrices as the language of features and models, and derivatives as the engine of optimization (gradient-based learning).

**Applied Methods & Algorithms**

- Linear algebra with NumPy: vectors, matrices, element-wise ops, matrix multiplication, dimensional reasoning
- Calculus for ML: analytic derivatives with **SymPy**, visualization of functions and slopes with Matplotlib
- Intuition for how change in inputs maps to change in outputs (learning curves / sensitivity)

**Notebooks**


| Notebook                                                   | Focus                   |
| ---------------------------------------------------------- | ----------------------- |
| `MY_HW_2_1_Матриці_і_вектори_(вступ_до_лін_алгебри).ipynb` | Matrices & vectors      |
| `MY_HW_2_1_Функції_і_похідні.ipynb`                        | Functions & derivatives |


---

### 03 — Linear and Logistic Regression

**Business Goal & Context**  
Solve real predictive problems end to end:

- **Insurance / medical charges** — predict costs from age (non-smokers) via OLS and gradient descent
- **Used car pricing** (`cars.csv`) — multivariate regression with categorical encoding and scaling
- **Bank customer churn (Kaggle)** — binary classification with logistic regression, feature pipelines, and competition submissions
- Mathematical grounding of logistic regression (sigmoid, hypothesis, loss gradients) implemented in NumPy

**Applied Methods & Algorithms**

- Ordinary Least Squares (NumPy) and **full-batch gradient descent**; learning-rate experiments
- Multivariate **LinearRegression**, feature scaling (`StandardScaler`), One-Hot / Ordinal encoding, train/test split, RMSE
- Logistic regression from scratch (sigmoid, hypothesis, gradient of log-loss)
- Production-style sklearn workflow: `MinMaxScaler`, `OneHotEncoder`, confusion matrix, ROC/AUC, F1
- **sklearn Pipelines** + `ColumnTransformer` + **PolynomialFeatures**; Ridge / Lasso / ElasticNet experiments
- Overfitting vs underfitting diagnostics and Kaggle submission workflow

**Notebooks**


| Notebook                                                     | Focus                                   |
| ------------------------------------------------------------ | --------------------------------------- |
| `HW_2_1_Побудова_лінійної_регресії_за_одною_ознакою.ipynb`   | Univariate linear regression (OLS + GD) |
| `HW_2_1_Лінійна_регресія_від_багатьох_змінних.ipynb`         | Multivariate car price prediction       |
| `HW_2_2_Математичне_формулювання_логістичної_регресії.ipynb` | Logistic regression math (NumPy)        |
| `HW_2_2_Логістична_регресія_з_scikit_learn.ipynb`            | Bank churn — logistic baseline + Kaggle |
| `HW_2_2_Поліноміальні_ознаки_Pipelines.ipynb`                | Polynomial features & Pipelines         |


---

### 04 — Tree-Based Models and Boosting

**Business Goal & Context**  
Improve bank customer churn prediction beyond linear baselines using interpretable trees and state-of-the-art boosting, targeting competition metric **ROC-AUC**. Preprocessing is modularized into `process_bank_churn.py` for reuse across experiments.

**Applied Methods & Algorithms**

- **DecisionTreeClassifier**: depth control, tree visualization, feature importances, bias–variance diagnosis
- Modular data prep: stratified split, scaling, encoding, reusable `preprocess_data` / `preprocess_new_data`
- **XGBoost** and **LightGBM** with native categorical / missing-value handling
- Bayesian-style hyperparameter search with **Hyperopt** (TPE)
- Model comparison against prior logistic / pipeline baselines

**Notebooks**


| Notebook                               | Focus                                  |
| -------------------------------------- | -------------------------------------- |
| `HW_2_3_Дерева_прийняття_рішень.ipynb` | Decision trees + modular preprocessing |
| `HW_2_4_Алгоритми_бустингу.ipynb`      | XGBoost, LightGBM, Hyperopt tuning     |


> Shared helper: `[process_bank_churn.py](./process_bank_churn.py)` (repo root) — used by tree / kNN workflows.

---

### 05 — Advanced ML and Clustering

**Business Goal & Context**

- **Customer segmentation (supervised, imbalanced):** multiclass marketing segmentation with severe class imbalance — improve recall/precision via resampling and OvR / OvO strategies
- **Bank churn (instance-based learning):** kNN with systematic hyperparameter search and simple ensembles
- **Customer Personality Analysis (unsupervised):** cluster marketing campaign customers to adapt products and messaging by segment

**Applied Methods & Algorithms**

- Imbalanced learning: **SMOTENC**, **SMOTE-Tomek**, multiclass **One-vs-Rest** / **One-vs-One** logistic regression, classification reports
- **k-Nearest Neighbors**, **GridSearchCV** / **RandomizedSearchCV**, AUROC monitoring, bias–variance analysis
- Clustering: **K-Means**, hierarchical clustering (linkage / dendrogram), **OPTICS**; scaling, silhouette-oriented evaluation, segment profiling

**Notebooks**


| Notebook                                                  | Focus                                |
| --------------------------------------------------------- | ------------------------------------ |
| `HW_2_2_Незбалансована_багатокласова_класифікація.ipynb`  | Imbalanced multiclass classification |
| `HW_2_4_kNN_Кросвалідація_і_тюнинг_гіперпараметрів.ipynb` | kNN, CV & hyperparameter tuning      |
| `HW_Алгоритми_кластеризації.ipynb`                        | Customer personality clustering      |


---

### 06 — Regression: House Prices and Stock Prices

**Business Goal & Context**  
Compare classical regression models on two tasks with different structure:

- **Boston Housing** — predict the median house price in a district from 13 socio-economic features
- **Google Stock Price** — predict the next day's opening price from today's prices and trading volume

**Applied Methods & Algorithms**

- Linear Regression (with and without intercept), Ridge with different `alpha`, Polynomial Regression, Polynomial + Ridge
- `Pipeline` with `PolynomialFeatures` and `StandardScaler`, scaler fitted on the training set only
- `GridSearchCV` with `KFold` for tabular data and `TimeSeriesSplit` for the time series (no shuffling, no look-ahead)
- Metrics: R², RMSE, MAE, MAPE; learning curves and overfitting diagnostics

**Results**

- Boston Housing: the relation is nonlinear, so degree-2 polynomial features with Ridge improve R² from 0.75 to 0.82
- Google Stock: tomorrow's opening price depends almost linearly on today's prices, so a simple linear model is enough (R² 0.97, MAPE 0.6%)
- High-degree polynomials overfit once the number of features approaches the number of rows

**Notebooks**

| Notebook | Focus |
| --- | --- |
| `Portfolio_Regression_Voinalovych.ipynb` | Regression models, tuning and validation on two datasets |

**Data:** Boston Housing is loaded from the original [CMU StatLib](http://lib.stat.cmu.edu/datasets/boston) source. Google stock prices: [Kaggle dataset](https://www.kaggle.com/datasets/rahulsah06/gooogle-stock-price) (`Google_Stock_Price_Train.csv` and `Google_Stock_Price_Test.csv`, put into a `gooogle-stock-price/` folder next to the notebook).

---

### 07 — Bank Marketing: Term Deposit Classification

**Business Goal & Context**  
Predict whether a bank client will subscribe to a term deposit after a marketing call, so the bank can call the clients most likely to say yes. The data has ~41k calls with a 89/11 class imbalance.

**Applied Methods & Algorithms**

- EDA with hypothesis checks for every feature; `unknown` values treated as a separate category where they carry signal
- Leakage control: `duration` is removed (known only after the call); IQR bounds, month grouping by conversion, mode imputation, scaling and one-hot encoding are fitted on the training set only, inside `Pipeline` + `ColumnTransformer`
- Logistic Regression (with `class_weight='balanced'`), kNN, Decision Tree, XGBoost with `scale_pos_weight`; scaling only for the linear and distance-based models
- XGBoost tuning with `RandomizedSearchCV` and **Hyperopt** (TPE), `StratifiedKFold` cross-validation on the whole pipeline
- Threshold selection by F1, feature importance, **SHAP**, error analysis (FN / FP profiles), final evaluation on a held-out test set

**Results**

- Best model: XGBoost (Hyperopt), threshold 0.611 — test ROC-AUC 0.798, recall 0.57, precision 0.43 for the positive class
- About 4 in 10 calls from the model's list succeed, compared with 1 in 9 without the model
- Most important drivers: interest rate (`euribor3m`), previous contact and its outcome, contact type, seasonality
- With `duration` the ROC-AUC would be 0.94, which shows how strong the leakage would be

**Notebooks**

| Notebook | Focus |
| --- | --- |
| `Bank_Marketing_Term_Deposit.ipynb` | Leakage-safe preprocessing, model comparison, tuning, SHAP and error analysis (notebook in Ukrainian) |

**Data:** [Bank Marketing, Kaggle](https://www.kaggle.com/datasets/sahistapatel96/bankadditionalfullcsv) (`bank-additional-full.csv`).

---

## Key Skills Demonstrated

- End-to-end ML workflow: data loading → EDA → preprocessing → modeling → evaluation → iteration
- Feature engineering & encoding (numeric scaling, one-hot / ordinal, polynomial features)
- Reproducible **Pipelines** and modular Python preprocessing modules
- Supervised learning: linear/logistic regression, decision trees, kNN, XGBoost, LightGBM
- Unsupervised learning: K-Means, hierarchical clustering, OPTICS
- Handling **imbalanced** and **multiclass** problems (SMOTE family, OvR / OvO)
- Model selection: train/validation splits, cross-validation, Grid/Random search, Hyperopt
- Evaluation metrics: RMSE, accuracy, precision/recall/F1, ROC-AUC, confusion matrices
- Statistical literacy: descriptive stats, hypothesis testing, linear algebra & calculus for ML
- Business storytelling: churn risk, credit risk EDA, pricing, and customer segmentation insights

---

## How to Navigate

1. Start with **01** and **02** if you want the analytical / math foundation.
2. Follow **03 → 04 → 05 → 06 → 07** for a progressive ML path on increasingly complex problems (especially the bank churn track).
3. Open notebooks in Jupyter / VS Code / Google Colab. For churn notebooks that import `process_bank_churn`, keep the project root on `PYTHONPATH` or run with the repository root as the working directory.

---

---

