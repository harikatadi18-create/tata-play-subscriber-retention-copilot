# Tata Play Subscriber Retention & Support Copilot

An AI-powered subscriber analytics and support application that combines machine learning, customer segmentation, revenue-risk analysis, automated ticket processing, and policy-based customer support.

**GitHub Repository:** [tata-play-subscriber-retention-copilot](https://github.com/harikatadi18-create/tata-play-subscriber-retention-copilot)

## 1. Project Overview

The Tata Play Subscriber Retention & Support Copilot is designed to help understand subscriber churn, identify customers who may leave, estimate revenue at risk, and assist support teams with customer queries and retention recommendations.

The project uses synthetic subscriber data and policy documents generated for this capstone.

## 2. Project Objectives

- Clean and prepare subscriber and recharge datasets.
- Build SQL-based analytical queries.
- Predict subscriber churn using machine learning.
- Segment subscribers using K-means clustering.
- Apply Ridge and Lasso regression to estimate next-cycle recharge amounts.
- Estimate expected monthly revenue at risk.
- Classify support tickets and extract structured information.
- Build a policy-based support copilot.
- Generate policy-aligned retention recommendations.
- Provide a Flask web dashboard for exploring project results.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Core development |
| Pandas, NumPy | Data processing |
| Scikit-learn | Machine learning |
| SQLAlchemy | Database operations |
| SQLite | Data storage |
| Pydantic | Structured output validation |
| ChromaDB | Vector database for policy retrieval |
| Sentence Transformers | all-MiniLM-L6-v2 policy embeddings |
| Flask | Web application |
| HTML, CSS, JavaScript | Frontend |
| Chart.js | Dashboard charts |
| Matplotlib | Data visualization |
| Joblib | Model persistence |
| Git and GitHub | Version control |

## 4. Project Modules


### Part A â€” Data Foundation: Audit, Clean, Store and Query

#### 1. Raw Data Audit

The raw datasets were audited before cleaning.

| Audit Metric | Subscribers | Recharges |
|---|---:|---:|
| Original rows | 2,415 | 13,055 |
| Exact duplicate rows | 15 | 60 |
| Distinct IDs | 2,400 subscriber IDs | 12,995 recharge IDs |
| Missing age | 99 | â€” |
| Age outside 10â€“100 | 6 | â€” |
| Missing payment mode | 116 | â€” |
| Distinct raw city spellings | 22 | â€” |
| Distinct raw auto-renew spellings | 6 | â€” |
| Missing next-cycle recharge | 516 | â€” |
| Amounts not in plain numeric format | â€” | 366 |
| Distinct raw status spellings | â€” | 6 |
| Orphan recharge records | â€” | 10 |

The complete column-level audit, including data types, missing counts and missing percentages, is saved in `reports/raw_data_audit.json`.

#### 2. Subscriber Cleaning

Cleaning rules applied:

- Removed 15 exact duplicate rows, retaining 2,400 subscribers.
- Standardized city names into seven canonical cities:
  - Bangalore â†’ Bengaluru
  - Bombay â†’ Mumbai
  - Madras â†’ Chennai
  - Calcutta â†’ Kolkata
  - New Delhi â†’ Delhi
  - Hyd â†’ Hyderabad
- Standardized auto-renew values into `Yes` and `No`.
- Converted ages outside the 10â€“100 range into missing values.
- Retained missing age and payment-mode values without filling them.
- Converted the churn target into integer format.

Final subscriber checks:

| Metric | Result |
|---|---:|
| Clean subscriber rows | 2,400 |
| Missing ages | 104 |
| Missing payment modes | 114 |
| Churned subscribers | 514 |
| Churn percentage | 21.42% |

Final city distribution:

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

Auto-renew distribution:

| Auto Renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

#### 3. Recharge Cleaning

Cleaning rules applied:

- Removed 60 exact duplicate rows.
- Removed 10 recharge records referring to unknown subscriber IDs.
- Converted recharge amounts into numeric values.
- Rebuilt 364 invalid recharge amounts using the corresponding subscriber's `monthly_recharge_inr`.
- Standardized recharge status values to lowercase.
- Parsed recharge dates into date values.

Final recharge checks:

| Metric | Result |
|---|---:|
| Clean recharge rows | 12,985 |
| Rebuilt invalid amounts | 364 |
| Successful recharges | 11,442 |
| Failed recharges | 1,422 |
| Pending recharges | 121 |
| Missing recharge values | 0 |
| Total successful recharge amount | â‚¹64,57,573 |

No missing subscriber age or payment-mode values were imputed during Part A. Missing-value handling for machine-learning features belongs in the training pipeline to avoid data leakage.

#### 4. Clean Dataset Storage

The cleaned datasets are saved at:

- `data/clean/subscribers.csv`
- `data/clean/recharges.csv`
- `data/clean/plans.csv`

The plans dataset was copied unchanged.

The three clean tables were loaded into SQLite using pandas `DataFrame.to_sql()`.

Database location: `data/tataplay.db`

#### 5. SQL Analytical Queries

Four SQL queries were implemented in `sql/queries.sql` and executed using Python.

**Q1 â€” Revenue by Plan**

| Plan | Revenue (â‚¹) | Average Recharge (â‚¹) | Unique Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Only successful recharge records were included.

**Q2 â€” Subscribers Who Never Successfully Recharged**

- Total subscribers: 76
- Subscribers with zero tenure: 68

A LEFT JOIN preserves subscribers even when they have no matching successful recharge. An INNER JOIN would exclude those subscribers because they have no matching recharge record.

**Q3 â€” Ranking Subscribers Within Each City**

The query uses `RANK()`, `DENSE_RANK()` and `ROW_NUMBER()`.

`RANK()` assigns the same rank to tied values and leaves gaps after ties. `DENSE_RANK()` assigns the same rank to ties without leaving gaps. `ROW_NUMBER()` assigns a unique sequential number to every row.

`ROW_NUMBER()` is appropriate when exactly one top subscriber per city is required. The subscriber ID is used as a secondary ordering field to resolve ties consistently.

**Q4 â€” Running Recharge Total**

The successful recharge records for subscriber `TP00010` were ordered by recharge date and recharge ID.

- Number of successful recharge records: 5
- Final cumulative recharge amount: â‚¹2,490

SQL outputs and reference checks are saved in:

- `reports/sql_results.txt`
- `reports/sql_checks.json`


### Part B â€” Churn Prediction (28 Marks)

#### 1. Business Framing

The model supports the subscriber retention team in identifying subscribers who may churn so that appropriate retention offers can be considered.

| Question | Answer |
|---|---|
| Decision driven | Whether to offer a retention intervention |
| Actor | Subscriber retention team |
| Action | Prioritize subscribers for retention outreach |
| Target column | `churned` |
| Target type | Binary categorical target (0 = stayed, 1 = churned) |
| Cost of missing a churner | â‚¹1,200 |
| Cost of an unnecessary retention offer | â‚¹300 |

The cleaned dataset contains 2,400 subscribers:
- Stayed: 1,886 (78.58%)
- Churned: 514 (21.42%)

#### 2. Feature Engineering

Recharge features were calculated using records from 1 October 2025 through 31 March 2026, inclusive.

| Feature | Description |
|---|---|
| `n_success_6m` | Number of successful recharges |
| `n_failed_6m` | Number of failed recharges |
| `recency_days` | Days since the last successful recharge, relative to 31 March 2026 |

Subscribers without recharge records receive zero recharge counts. Subscribers without a successful recharge retain a missing `recency_days` value.

The final modelling table contains 2,400 subscribers and 18 columns, including the subscriber ID and target.

#### 3. Train, Validation and Test Split

The data was split using stratification and `random_state=42`.

| Dataset | Rows | Churners |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

- Training data is used to fit preprocessing and models.
- Validation data is used for model comparison, hyperparameter selection and threshold selection.
- Test data is held out for final evaluation after model selection.

#### 4. Leakage Experiment

Two columns were excluded from the final modelling features because they are not valid prediction-time inputs:

- `closure_request_logged`
- `next_cycle_recharge_inr`

A Random Forest with 100 estimators and `random_state=42` was used to demonstrate their effect.

| Experiment | Accuracy | F1-score |
|---|---:|---:|
| With leakage columns | 0.9833 | 0.9612 |
| Without leakage columns | 0.8229 | 0.5143 |

The leakage columns contain information that would not legitimately be available at the intended prediction time. Their inclusion produces misleadingly high validation performance, so they are excluded from the deployable model.

#### 5. Preprocessing

A single `ColumnTransformer` was used inside the modelling pipelines.

**Numeric features (12):**
- Median imputation
- Standard scaling

**Categorical features (4):**
- Most-frequent imputation
- One-hot encoding with `handle_unknown="ignore"`

Preprocessing was fitted only on training rows.

| Check | Result |
|---|---:|
| Transformed feature columns | 31 |
| Learned age median | 38.0 |
| Training tenure scaler mean | 22.6528 |
| Missing values after transformation | 0 |

The training tenure mean differs from the full-dataset mean because the scaler learns its parameters using training rows only. This prevents information from held-out data influencing preprocessing.

#### 6. Baseline and Model Comparison

The majority-class baseline predicts that every subscriber will stay.

| Model | Training Accuracy | Validation Accuracy | Validation Precision | Validation Recall | Validation F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline | â€” | 0.7854 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression | 0.8333 | 0.8333 | 0.6456 | 0.4951 | 0.5604 |
| Decision Tree | 1.0000 | 0.7500 | 0.4286 | 0.4951 | 0.4595 |
| Random Forest | 1.0000 | 0.8229 | 0.6250 | 0.4369 | 0.5143 |

The unrestricted Decision Tree and Random Forest achieve perfect training accuracy but lower validation performance. This gap indicates overfitting: the models learn patterns specific to training data that do not generalize equally well.

#### 7. Decision Tree Depth Sweep

| Maximum Depth | Training Accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.8146 | 0.4339 |
| 2 | 0.8319 | 0.4129 |
| 3 | 0.8389 | 0.4076 |
| 4 | 0.8438 | 0.4217 |
| 5 | 0.8625 | 0.5288 |
| 6 | 0.8826 | 0.5446 |
| 7 | 0.9076 | 0.4880 |
| 8 | 0.9243 | 0.4893 |
| 9 | 0.9438 | 0.4679 |
| 10 | 0.9569 | 0.4404 |

Depth 6 achieved the highest validation F1 in this experiment. As tree depth increases, training accuracy rises, but validation F1 eventually declines, indicating overfitting.

#### 8. Hyperparameter Tuning

Five-fold stratified cross-validation was used with `shuffle=True` and `random_state=42`. The scoring metric was F1, and only training rows were used.

**Logistic Regression**

Search values for `C`: 0.01, 0.1, 1, 10, 100.

- Best C: 100
- Mean CV F1: 0.5073
- Standard deviation: 0.0352

**Random Forest**

Search grid:
- `n_estimators`: 50, 100, 150
- `max_depth`: 3, 4, 5, 6, 8
- `max_features`: 3, 4, 5

This gives 45 parameter combinations and 225 cross-validation fits.

- Best estimators: 100
- Best maximum depth: 8
- Best maximum features: 5
- Mean CV F1: 0.4385
- Standard deviation: 0.0614

Logistic Regression was more consistent across folds because its CV F1 standard deviation was lower.

#### 9. Cost-Based Threshold Selection

The business cost function is:

`Total Cost = (1,200 Ã— False Negatives) + (300 Ã— False Positives)`

Thresholds from 0.10 through 0.90, in increments of 0.05, were evaluated on validation data.

| Model | Selected Threshold | Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.20 | â‚¹56,400 |
| Random Forest | 0.30 | â‚¹53,100 |

Random Forest was selected because it achieved the lower validation cost. The test set was not used to choose the model or threshold.

#### 10. Final Test Evaluation

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| TN | 275 | 310 |
| FP | 102 | 67 |
| FN | 17 | 29 |
| TP | 86 | 74 |
| Accuracy | 0.7521 | 0.8000 |
| Precision | 0.4574 | 0.5248 |
| Recall | 0.8350 | 0.7184 |
| F1-score | 0.5911 | 0.6066 |
| Total cost | â‚¹51,000 | â‚¹54,900 |

The test-set reference costs are:

- No retention action: â‚¹123,600
- Offer every subscriber: â‚¹113,100

Random Forest remains the selected model because selection was based on validation cost, not test cost. Its test cost is â‚¹54,900, its recall is 0.7184, and its F1-score is 0.6066.

Logistic Regression has a lower test cost in this particular evaluation, but selecting it after seeing test results would violate the held-out evaluation procedure.

#### 11. Model Interpretation

The five highest Random Forest feature importances are:

| Feature | Importance |
|---|---:|
| `support_calls_90d` | 0.1961 |
| `recency_days` | 0.0906 |
| `tenure_months` | 0.0818 |
| `n_success_6m` | 0.0786 |
| `hd_hours_per_week` | 0.0668 |

Selected Logistic Regression coefficients:

| Feature | Coefficient | Interpretation |
|---|---:|---|
| `support_calls_90d` | +1.0747 | Higher support-call counts are associated with higher predicted churn odds. |
| `tenure_months` | -0.5112 | Longer tenure is associated with lower predicted churn odds. |
| `n_failed_6m` | +0.2111 | More failed recharges are associated with higher predicted churn odds. |

These relationships describe model associations and do not establish causation.

#### 12. Saved Outputs

| File | Purpose |
|---|---|
| `data/processed/subscriber_features.csv` | Engineered modelling table |
| `outputs/churn_model.joblib` | Selected Random Forest pipeline |
| `outputs/test_scores.csv` | Test subscriber probabilities and predictions |
| `outputs/churn_training_summary.json` | Split, selection and evaluation summary |
| `outputs/simple_model_comparison.csv` | Baseline and simple model results |
| `outputs/decision_tree_depth_sweep.csv` | Tree depth experiment |
| `outputs/feature_importances.csv` | Random Forest feature importances |
| `outputs/logistic_regression_coefficients.csv` | Logistic Regression coefficients |
| `outputs/logistic_regression_validation_thresholds.csv` | Logistic Regression validation cost curve |
| `outputs/random_forest_validation_thresholds.csv` | Random Forest validation cost curve |

The selected pipeline was saved and reloaded. Predictions from the reloaded model matched the original model's predictions exactly.

The preprocessing pipeline and threshold-selection process did not use test rows. The test set was reserved for final evaluation.

### Part C — Customer Segmentation and Revenue Analysis

- Applied K-Means clustering to all 2,400 cleaned subscribers and identified four interpretable customer segments.
- Evaluated clustering for K=2 through K=8 using inertia and silhouette scores.
- Analysed segment profiles, churn rates, and usage-feature correlations.
- Built Linear Regression, Ridge, and Lasso pipelines to predict next-cycle recharge.
- Tuned Ridge and Lasso using five-fold cross-validation.
- Analysed Lasso feature selection and coefficient stability.
- Generated a top-15 revenue-at-risk retention priority list using Part B churn probabilities.

### Part D â€” Support Copilot and Retention

- Implemented ticket classification.
- Extracted structured ticket information.
- Used Pydantic models for validation.
- Implemented policy document retrieval and policy-based answers.
- Evaluated supported and unsupported policy questions.
- Generated subscriber-level retention recommendations.
- Tracked mock LLM usage.

## 5. Model Evaluation Results

### Churn Prediction

The final Part B results, including the validation-based model selection,
cost-based threshold analysis and held-out test evaluation, are documented
in the Part B section above.

The selected model is the Random Forest pipeline, with a validation-selected
threshold of 0.30.

### Revenue Prediction

| Metric | Linear Regression | Ridge | Lasso |
|---|---:|---:|---:|
| Test R² | 0.9930 | 0.9930 | 0.9930 |
| MAE | 20.1567 | 20.1564 | 20.1135 |
| RMSE | 24.7015 | 24.7010 | 24.6488 |

| Model | Best alpha | Mean CV R² |
|---|---:|---:|
| Ridge | 0.01 | 0.9941 |
| Lasso | 0.10 | 0.9941 |

Lasso achieved the lowest test MAE and RMSE among the three models.

These results are based on synthetic data and should not be interpreted as guaranteed real-world performance.

### Policy Evaluation

| Metric | Result |
|---|---:|
| Total Questions | 16 |
| Correct Questions | 16 |
| Overall Accuracy | 100% |
| Answerable Questions | 12 |
| Unsupported Questions | 4 |

## 6. Revenue Risk Analysis

Part C generated a retrospective top-15 retention priority list using Part B churn probabilities and predicted next-cycle recharge.

| Metric | Result |
|---|---:|
| Subscribers in priority list | 15 |
| Top-15 calculated revenue at risk | INR 8,716.53 |
| Actual churners in top 15 | 12 |
| Required minimum actual churners | 9 |

The priority list is illustrative and uses held-out test subscribers whose actual churn outcomes are already known. It should not be interpreted as a forward-looking retention evaluation.

## 7. Web Application Features

The Flask application provides five main pages:

1. **Dashboard** â€” subscriber metrics, revenue indicators, churn-risk distribution and customer segments.
2. **Subscribers** â€” subscriber search and risk-category filtering.
3. **Support Copilot** â€” policy-based question answering with source documents.
4. **Ticket Management** â€” processed ticket classifications and extracted fields.
5. **Retention** â€” subscriber-level retention recommendations and policy sources.

## 8. Project Structure

```text
tata-play-subscriber-retention-copilot/
â”‚
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/
â”‚   â”œâ”€â”€ clean/
â”‚   â”œâ”€â”€ processed/
â”‚   â”œâ”€â”€ policies/
â”‚   â””â”€â”€ tataplay.db
â”‚
â”œâ”€â”€ sql/
â”‚   â””â”€â”€ queries.sql
â”‚
â”œâ”€â”€ reports/
â”‚   â”œâ”€â”€ raw_data_audit.json
â”‚   â”œâ”€â”€ cleaning_summary.json
â”‚   â”œâ”€â”€ sql_results.txt
â”‚   â””â”€â”€ sql_checks.json
â”‚
â”œâ”€â”€ models/
â”œâ”€â”€ notebooks/
â”œâ”€â”€ outputs/
â”œâ”€â”€ src/
â”œâ”€â”€ static/
â”œâ”€â”€ templates/
â”‚
â”œâ”€â”€ app.py
â”œâ”€â”€ generate_data.py
â”œâ”€â”€ mock_llm.py
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ README.md
â””â”€â”€ .gitignore
```

## 9. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Visual Studio Code (recommended)

### Step 1 â€” Clone the repository

```bash
git clone https://github.com/harikatadi18-create/tata-play-subscriber-retention-copilot.git

cd tata-play-subscriber-retention-copilot
```

### Step 2 â€” Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### Step 3 â€” Install dependencies

```bash
python -m pip install -r requirements.txt
```

## 10. Run the Complete Project

Run the following commands from the project root directory, in order, after installing the requirements.

### Generate and prepare data

```powershell
python generate_data.py
python -m src.data_cleaning
python -m src.build_features
python -m src.database
```

### Part B — Churn Prediction

```powershell
python -m src.train_churn
```

### Part C — Segmentation and Revenue Analysis

```powershell
python -m src.part_c
```

### Part D — Support Copilot

```powershell
python -m src.ticket_classification
python -m src.ticket_extraction
python test_rag_retrieval.py
python test_keyword_baseline.py
python test_rag_answers.py
python test_rag_eval.py
python test_rag_chunk_comparison.py
python -m src.copilot
```

### Start the Flask application

```powershell
python app.py
```

Open the application at:

```text
http://127.0.0.1:5000
```

**Note:** The Part D RAG evaluation downloads the `all-MiniLM-L6-v2` embedding model when it is not already available locally. Mock LLM mode is used by default, so a paid API key is not required for offline reproduction.

## 11. LLM and Policy Support

### Offline Mock Mode

The project uses a deterministic mock LLM implementation by default.

- No paid API account or API key is required.
- LLM responses are reproducible for offline testing.
- The mock implementation supports testing retries, response validation, and usage tracking.

### Optional Live LLM Mode

The application also supports an optional live LLM mode through the OpenRouter API.

Configure the following environment variables before running the application:

**Windows PowerShell:**

```powershell
$env:LLM_MODE = "live"
$env:OPENROUTER_API_KEY = "your-openrouter-api-key"
```

Optional custom API endpoint:

```powershell
$env:OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
```

The configured model is `openai/gpt-4o-mini`.

To return to offline mock mode:

```powershell
$env:LLM_MODE = "mock"
```

Never commit API keys or other secrets to GitHub.

### Policy Support

Policy answers are evaluated against the provided policy evaluation dataset. Unsupported questions are designed to receive an insufficient-information response instead of an invented policy answer.

## 12. Important Notes

- The project uses synthetic data.
- Model metrics are specific to the generated dataset.
- The mock LLM is intended for reproducible testing and demonstration.
- The policy documents represent the supplied capstone dataset, not verified real-world Tata Play terms.
- Subscriber-level predictions are analytical outputs, not guarantees of future churn.

## 13. Future Enhancements

- Add authentication and role-based access.
- Add live database integration.
- Improve interactive subscriber analytics.
- Integrate a production LLM through a secured API.
- Add real-time ticket submission and processing.
- Deploy the Flask application.

## 14. Author

Developed as part of the Tata Play Subscriber Retention & Support Copilot capstone project.

**Repository:** https://github.com/harikatadi18-create/tata-play-subscriber-retention-copilot

---

## 15. Part C — Subscriber Segmentation and Revenue Analysis

Part C combines unsupervised learning, spend prediction, multicollinearity analysis, and retention prioritisation.

### 15.1 K-Means Subscriber Segmentation

The analysis uses all 2,400 cleaned subscribers and exactly three clustering features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

Features are standardised using `StandardScaler`. K-Means is evaluated for K=2 through K=8 with `n_init=10` and `random_state=42`.

The selected value is **K=4**, considering the elbow, silhouette results, and business interpretability.

K=2 produces the highest silhouette score (0.4199), but four clusters provide more actionable customer profiles. Inertia decreases as the number of clusters increases because additional clusters can fit the data more closely; therefore, the lowest inertia alone is not a sufficient selection criterion.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3728.22 | 0.4199 |
| 3 | 2812.96 | 0.3464 |
| 4 | 2193.93 | 0.3400 |
| 5 | 1781.09 | 0.3434 |
| 6 | 1502.48 | 0.3440 |
| 7 | 1292.83 | 0.3638 |
| 8 | 1191.42 | 0.3355 |

### 15.2 Segment Profiles and Business Actions

| Segment | Subscribers | Mean tenure | Mean weekly hours | Mean recharge (INR) | Churn rate |
|---|---:|---:|---:|---:|---:|
| Value Regulars | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| Loyal Engaged | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| At-Risk Newcomers | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

Business interpretation:

- **Value Regulars:** Consider affordable bundles and relevant add-ons.
- **Loyal Engaged:** Encourage continued engagement through loyalty and renewal benefits.
- **Premium:** Prioritise premium service and relevant upgrades.
- **At-Risk Newcomers:** Focus on onboarding, early support, and understanding dissatisfaction.

Churn labels are used only to describe the resulting clusters, not as clustering features.

A hypothetical subscriber with 4 months of tenure, 15 weekly viewing hours, and a monthly recharge of INR 520 is assigned to At-Risk Newcomers. Its nearest-centroid distance is approximately 0.1529, and the manual assignment agrees with `KMeans.predict()`.

### 15.3 Correlation and Multicollinearity

The following pairs have absolute Pearson correlation greater than 0.90:

| Feature pair | Correlation |
|---|---:|
| Weekly hours and HD hours | 0.9788 |
| Weekly hours and sports hours | 0.9469 |
| Weekly hours and channels watched | 0.9378 |
| HD hours and sports hours | 0.9267 |
| HD hours and channels watched | 0.9208 |

The sports-hours and channels-watched correlation is approximately 0.8914, below the 0.90 threshold.

These strong relationships indicate multicollinearity: several usage variables contain overlapping information. This can make individual regression coefficients unstable even when overall prediction performance remains strong.

### 15.4 Next-Cycle Recharge Prediction

The target is `next_cycle_recharge_inr`. Training is restricted to subscribers with `churned = 0`.

The seven input features are:

- `monthly_recharge_inr`
- `tenure_months`
- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`
- `support_calls_90d`

An 80/20 train-test split with `random_state=42` produces 1,508 training rows and 378 test rows.

All models use a `StandardScaler` followed by the regression estimator. Ridge and Lasso alpha values are selected using five-fold `GridSearchCV` with R-squared scoring.

| Model | Test R² | MAE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.993 | 20.1567 | 24.7015 |
| Ridge | 0.993 | 20.1564 | 24.7010 |
| Lasso | 0.993 | 20.1135 | 24.6488 |

- Best Ridge alpha: **0.01**; mean CV R²: **0.9941**.
- Best Lasso alpha: **0.1**; mean CV R²: **0.9941**.

Lasso assigns zero coefficients to `tenure_months`, `hours_watched_per_week`, and `channels_watched`. This is consistent with its ability to remove redundant predictors when features are strongly correlated.

### 15.5 Coefficient Stability

Five different 80% samples of the training data are used to compare the standardised coefficient for `hours_watched_per_week`.

| Model | Population standard deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge (alpha=30) | 0.8955 |

Ridge produces a smaller coefficient variation in this experiment. This illustrates how regularisation can improve coefficient stability when predictors are correlated. Individual coefficients should still be interpreted cautiously.

### 15.6 Revenue-at-Risk Prioritisation

The best Ridge model predicts next-cycle recharge for all 480 Part B test subscribers, including churners.

Revenue at risk is calculated as:

`churn_probability × predicted_next_recharge_inr`

The 15 subscribers with the highest calculated revenue at risk are saved in `outputs/retention_priority.csv`.

- Top-15 calculated revenue at risk: **INR 8,716.53**.
- Actual churners in the top 15: **12**.
- Required minimum actual churners: **9**.

**Evaluation limitation:** The priority list uses Part B test subscribers whose actual churn outcomes are already known in the dataset. It is an illustrative retrospective prioritisation exercise, not an independent forward-looking evaluation of retention performance.

### 15.7 Part C Output Files

| Output | Purpose |
|---|---|
| `outputs/kmeans_evaluation.csv` | K=2–8 evaluation metrics |
| `outputs/segments.csv` | Subscriber-to-segment assignments |
| `outputs/segment_profiles.csv` | Segment-level statistics |
| `outputs/usage_correlations.csv` | Feature pairs above the correlation threshold |
| `outputs/usage_correlation_matrix.csv` | Full usage correlation matrix |
| `outputs/spend_model_comparison.csv` | Regression test metrics |
| `outputs/best_ridge_spend_model.joblib` | Saved best Ridge pipeline |
| `outputs/lasso_coefficients.csv` | Lasso feature coefficients |
| `outputs/coefficient_stability.csv` | Coefficient stability results |
| `outputs/retention_priority.csv` | Top-15 retention priority list |

Run the complete Part C workflow from the project root:

```bash
python -m src.part_c
```

## Part D — Support Copilot and Retention Results

### 1. Reliable LLM Client

Implemented `src/llm_client.py` with offline mock mode enabled by default and an optional live API-compatible mode.

**Implementation**
- Sends the model name `openai/gpt-4o-mini`, messages, temperature and token limit.
- Builds the required Bearer Authorization and Content-Type headers.
- Retries HTTP 429 responses up to three times using exponential backoff.
- Does not retry client errors such as HTTP 400, 401 or 404.
- Tracks prompt tokens, completion tokens and request usage.
- Warns when the response finish reason is `length`.
- Reads live API credentials from an environment variable rather than hardcoding a key.

**Validation demonstrations**
- Missing Authorization and incorrect URL produce the expected 401 and 404 errors.
- A short token limit produces a length-limited response.
- The mock demonstrates stateless behaviour between independent requests and context retention within a message history.
- Thirty simple calls exercise three rate-limited responses; the client recovers and makes 33 total HTTP calls.

The supplied `mock_llm.py` is used without modification. Live mode is optional; the project can be reproduced offline.

### 2. Ticket Classification and Prompt Design

Implemented three prompt strategies using LangChain `ChatPromptTemplate`, a callable LLM stage and `StrOutputParser`.

Four unreadable placeholder tickets containing only `...` were excluded from classification evaluation. The remaining 146 readable tickets were evaluated against their true categories.

| Prompt strategy | Valid labels | Correct predictions | Accuracy |
|---|---:|---:|---:|
| Weak prompt | 0/146 | 0/146 | 0.00% |
| Zero-shot prompt | 146/146 | 123/146 | 84.25% |
| Few-shot prompt | 146/146 | 142/146 | 97.26% |

The few-shot prompt uses 13 examples from `few_shot_examples.csv`. Each prompt experiment was run after resetting the mock state. Eighteen rate-limited responses were recovered in each experiment.

**Few-shot classification errors**

| Ticket | Actual category | Predicted category |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

All four errors involve multiple intents or misleading keywords. Examples with negation and competing intents, together with instructions to prioritise the customer's primary requested action, could reduce these errors.

Chain-of-Thought prompting can help with complex tasks requiring multiple reasoning steps. It was not necessary for this predefined-label task because few-shot prompting already achieved 97.26% accuracy, without the additional token cost.

### 3. Structured Ticket Extraction

Implemented structured extraction using Pydantic v2, `PydanticOutputParser` and a LangChain prompt pipeline.

The `TicketRecord` schema validates:
- Optional subscriber ID.
- Category restricted to billing, signal, plan change, cancellation or other.
- Urgency as an integer from 1 to 5.
- Refund intent as a Boolean.

Validation demonstrations confirmed that string urgency `"3"` is converted to integer `3`, urgency `9` raises a range validation error, and an unsupported category raises a literal validation error.

All 150 tickets were processed in their original order. Invalid model responses were retried with the validation error added to the conversation history.

| Extraction result | Tickets |
|---|---:|
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Manual review after retries | 4 |
| Total | 150 |

The 32 first-attempt failures consisted of 16 invalid JSON responses and 16 schema violations. The invalid JSON group included 12 responses wrapped in chatty prose and four unreadable placeholder tickets. Schema violations included six urgency values outside the permitted range and ten invalid categories.

Among the 146 valid extractions, 31 records indicated a refund request and 75 had a null subscriber ID. Missing information was not invented.

### 4. Retrieval-Augmented Policy Assistant

Implemented a policy assistant using ChromaDB and the `all-MiniLM-L6-v2` sentence-transformer embedding model.

**Implementation**
- Loaded five policy documents from `data/policies/`.
- Used character chunks of 400 with an overlap of 60.
- Indexed 13 chunks in an in-memory ChromaDB collection.
- Configured cosine distance and retrieved the top three chunks.
- Used retrieved policy context to ground answers.
- Applied a similarity threshold of 0.32.
- Returned the exact fallback response for unsupported questions: `I don't have enough information to answer that.`

**Retrieval evaluation**

Evaluated 16 questions from `data/raw/policy_eval.csv`, comprising 12 answerable and four unanswerable questions.

| Metric | Result |
|---|---:|
| Semantic retrieval top-1 accuracy | 12/12 |
| Semantic retrieval top-3 accuracy | 12/12 |
| Keyword baseline top-1 accuracy | 9/12 |
| Correct grounded answers | 12/12 |
| Correct unsupported fallbacks | 4/4 |

Answerable-question top-1 similarities ranged from 0.334 to 0.637. Unanswerable-question similarities ranged from -0.047 to 0.304. The 0.32 threshold separates these evaluation results, but the narrow margin requires further validation.

The keyword baseline lowercases alphabetic tokens, removes `mock_llm.STOP` words, counts shared words and resolves ties alphabetically. Semantic retrieval performed better because it can match meaning even when the question and policy use different wording.

**Chunk-size comparison**

| Metric | 400/60 | 200/30 |
|---|---:|---:|
| Total chunks | 13 | 25 |
| Expected facts in top three chunks | 12/12 | 11/12 |
| Correct grounded answers | 12/12 | 8/12 |

Smaller chunks sometimes separated policy conditions from the facts needed to answer a question. The 400/60 configuration performed better on this evaluation set.

### 5. Retention Copilot

Implemented `src/copilot.py` to generate policy-grounded retention briefs for the 15 subscribers in `outputs/retention_priority.csv`.

**Implementation**
- Reads subscriber tenure and six-month recharge facts from the SQLite database.
- Uses the Part B feature table and saved churn model to reconstruct and score each subscriber.
- Checks the reconstructed churn probability against the stored probability to four decimal places.
- Assigns High risk at probability >= 0.40, Medium at >= 0.20, and Low otherwise.
- Retrieves the subscriber's segment from `outputs/segments.csv`.
- Retrieves the top three policy chunks for each subscriber.
- Generates a structured response and validates it with Pydantic.
- Checks subscriber ID, risk band and policy source consistency.
- Writes one JSONL record per priority subscriber.

**Verified results**

| Metric | Result |
|---|---:|
| Priority subscribers processed | 15 |
| Valid retention briefs | 15 |
| Manual-review records | 0 |
| First-attempt successes | 15 |
| Duplicate subscriber IDs | 0 |
| Missing briefs | 0 |
| Valid policy-source references | 15 |

**Risk distribution**

| Risk band | Subscribers |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |

**Recommendation distribution**

| Recommended action | Subscribers |
|---|---:|
| Auto-renew setup call and 7-day grace extension | 4 |
| 15% loyalty discount on the next three recharges | 4 |
| Free add-on pack for two months | 6 |
| No retention offer; continue monitoring | 1 |

All 15 generated briefs cite `retention_offers_policy.txt`. These counts reflect the actual saved model scores, SQL-derived subscriber facts and policy rules in this run; they are not adjusted to force a reference distribution.

### 6. Part D Output Files

| File | Purpose |
|---|---|
| `outputs/llm_usage.json` | LLM usage statistics for the most recent run |
| `outputs/ticket_classification.csv` | Ticket classification predictions |
| `outputs/ticket_extractions.jsonl` | Structured extraction results for 150 tickets |
| `outputs/rag_eval.csv` | Retrieval scores and grounded/ungrounded answers for 16 policy questions |
| `outputs/retention_briefs.jsonl` | Validated retention briefs for 15 priority subscribers |

### 7. Reproducibility

Run the following commands from the repository root after installing the requirements:

```bash
python -m src.ticket_classification
python -m src.ticket_extraction
python test_rag_retrieval.py
python test_keyword_baseline.py
python test_rag_answers.py
python test_rag_eval.py
python test_rag_chunk_comparison.py
python -m src.copilot
```

The RAG evaluation uses the free `all-MiniLM-L6-v2` embedding model. The mock LLM is used for offline LLM calls, so no paid API account or API key is required.

### 8. Limitations

- The subscriber and recharge datasets are synthetic and may not represent real customer behaviour.
- The mock LLM is deterministic and does not represent the full capabilities or variability of a production language model.
- The RAG threshold was evaluated on a small set of 16 questions; its narrow separation margin needs broader testing.
- The priority subscriber list is limited to 15 records and does not establish performance across the full subscriber population.
- Retention recommendations have not been tested through real customer campaigns, so their impact on churn and revenue is unknown.
- The churn model and policy rules should be monitored and recalibrated using new operational data before production deployment.

