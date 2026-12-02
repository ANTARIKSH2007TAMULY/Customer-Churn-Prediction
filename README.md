# Customer Churn Prediction (`exit_status`)

This repository contains the machine learning notebook for predicting whether a financial institution customer exits (`exit_status`) and generating predictions evaluated by **F1 score**.

## Task & Submission Overview
- **Target Variable:** `exit_status` (customer exit prediction)
- **Evaluation Metric:** `f1_score`
- **Submission Format:** CSV with columns `id,exit_status`

## Dataset Summary
The dataset (`train.csv` and `test.csv`) includes customer demographic, account, and activity fields:
- **Identifier / Dropped Columns:** `record_id` (index), `customer_id`, `last_name`
- **Demographic & Account Features:** `credit_score`, `country`, `gender`, `age`, `tenure`, `acc_balance`, `prod_count`, `has_card`, `is_active`, `estimated_salary`
- **Target Variable:** `exit_status`

## Notebook Workflow (Rubrics 1–9)
1. **Data Loading & Split:** Loads `train.csv` and `test.csv` and separates `exit_status` as `y_train`.
2. **Rubric 1 — Column Data Types:** Inspects feature data types using `train_data.dtypes`.
3. **Rubric 2 — Numeric Summary Statistics:** Computes descriptive statistics (`mean`, `std`, `min`, quartiles, `max`) for numeric columns.
4. **Rubric 3 — Missing Values & Imputation:** Checks missing values via `train_data.info()`, applies median imputation (`credit_score`, `acc_balance`) and mode imputation (`prod_count`) via `SimpleImputer` and `ColumnTransformer`, and fills missing `country` entries with `"UNKNOWN"`.
5. **Rubric 4 — Duplicate Handling:** Identifies and removes duplicate rows from the training set.
6. **Rubric 5 — Outlier Detection, Clipping & Feature Pruning:** Detects outliers using the IQR rule ($Q1 - 1.5 \times \text{IQR}$ and $Q3 + 1.5 \times \text{IQR}$), clips `credit_score`, `prod_count`, and `age`, and drops high-cardinality columns `last_name` and `customer_id`.
7. **Rubric 6 — Exploratory Visualizations:** Creates three plots from the processed training data:
   - Churn rate (%) by number of products (`prod_count`)
   - Age distribution by `exit_status`
   - Churn rate (%) by `country` (including missing/unknown values)
8. **Rubric 7 — Scaling & Encoding:** Applies `StandardScaler` to numerical features (`credit_score`, `acc_balance`, `age`, `tenure`, `estimated_salary`) and `OneHotEncoder` to categorical features (`country`, `gender`) using `ColumnTransformer`.
9. **Rubrics 7 & 8 — Model Building & Hyperparameter Tuning:** Uses `RandomizedSearchCV` (`n_iter=30`, 5-fold `StratifiedKFold`, `scoring="f1"`) across a `Pipeline` evaluating:
   - `LogisticRegression`
   - `DecisionTreeClassifier`
   - `RandomForestClassifier`
   - `KNeighborsClassifier`
   - `LinearSVC`
   - `GaussianNB`
   - `Perceptron`
10. **Rubric 9 — Model Comparison & Submission:** Summarizes the best configuration per model type (`val_F1`, `F1_std`, `fit_time_s`, `configs_tried`), generates test predictions with `estimator.best_estimator_`, and saves `submission_7.csv`.

## How to Run
1. Place `train.csv` and `test.csv` in the expected input directory (`/kaggle/input/competitions/mlp-sept-2026-kaggle-assignment-2/`).
2. Run all cells sequentially (`Save & Run All`) to reproduce preprocessing, cross-validation results, and `submission_7.csv`.
