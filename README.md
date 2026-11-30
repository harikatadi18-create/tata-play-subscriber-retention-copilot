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
| TF-IDF | Policy document retrieval |
| Flask | Web application |
| HTML, CSS, JavaScript | Frontend |
| Chart.js | Dashboard charts |
| Matplotlib | Data visualization |
| Joblib | Model persistence |
| Git and GitHub | Version control |

## 4. Project Modules

### Part A — Data Foundation, Cleaning and SQL

- Generated and inspected subscriber datasets.
- Removed duplicate subscriber records.
- Standardized inconsistent city, payment and status values.
- Cleaned recharge amounts and dates.
- Removed duplicate and orphan recharge records.
- Created subscriber-level features.
- Stored cleaned datasets in SQLite.
- Executed SQL analytical queries.

### Part B — Churn Prediction

Implemented and compared:

- Logistic Regression
- Random Forest Classifier

Model evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

**Best model:** Logistic Regression based on ROC-AUC.

### Part C — Customer Segmentation and Revenue Analysis

- Applied K-means clustering to identify four subscriber segments.
- Generated customer segment profiles.
- Applied Ridge and Lasso regression.
- Calculated expected monthly revenue at risk.
- Classified subscribers into Low, Medium and High risk categories.

### Part D — Support Copilot and Retention

- Implemented ticket classification.
- Extracted structured ticket information.
- Used Pydantic models for validation.
- Implemented policy document retrieval and policy-based answers.
- Evaluated supported and unsupported policy questions.
- Generated subscriber-level retention recommendations.
- Tracked mock LLM usage.

## 5. Model Evaluation Results

### Churn Prediction

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.7708 | 0.7979 |
| Precision | 0.4800 | 0.5227 |
| Recall | 0.8155 | 0.6699 |
| F1-score | 0.6043 | 0.5872 |
| ROC-AUC | 0.8631 | 0.8546 |

Logistic Regression was selected as the best model based on ROC-AUC.

### Revenue Prediction

| Metric | Ridge | Lasso |
|---|---:|---:|
| MAE | 20.1520 | 20.1564 |
| RMSE | 24.5889 | 24.6374 |
| R² | 0.9931 | 0.9930 |

Ridge Regression was selected based on RMSE.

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

| Metric | Result |
|---|---:|
| Total Subscribers | 2,400 |
| Monthly Revenue | ₹12,35,750 |
| Expected Monthly Revenue at Risk | ₹4,41,043.82 |
| High-Risk Subscribers | 646 |

## 7. Web Application Features

The Flask application provides five main pages:

1. **Dashboard** — subscriber metrics, revenue indicators, churn-risk distribution and customer segments.
2. **Subscribers** — subscriber search and risk-category filtering.
3. **Support Copilot** — policy-based question answering with source documents.
4. **Ticket Management** — processed ticket classifications and extracted fields.
5. **Retention** — subscriber-level retention recommendations and policy sources.

## 8. Project Structure

```text
tata-play-subscriber-retention-copilot/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── policies/
│
├── models/
├── notebooks/
├── outputs/
├── reports/
│
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── database.py
│   ├── train_churn.py
│   ├── clustering.py
│   ├── revenue_analysis.py
│   ├── revenue_regression.py
│   ├── support_copilot.py
│   ├── schemas.py
│   ├── llm_client.py
│   ├── ticket_processor.py
│   ├── rag_engine.py
│   ├── policy_evaluation.py
│   └── retention_brief.py
│
├── static/
├── templates/
│
├── app.py
├── generate_data.py
├── mock_llm.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 9. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Visual Studio Code (recommended)

### Step 1 — Clone the repository

```bash
git clone https://github.com/harikatadi18-create/tata-play-subscriber-retention-copilot.git

cd tata-play-subscriber-retention-copilot
```

### Step 2 — Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
python -m pip install -r requirements.txt
```

## 10. Run the Complete Project

Run the following commands from the project root directory in the given order:

```bash
python generate_data.py

python -m src.data_cleaning

python -m src.feature_engineering

python -m src.database

python -m src.train_churn

python -m src.clustering

python -m src.revenue_analysis

python -m src.revenue_regression

python -m src.ticket_processor

python -m src.policy_evaluation

python -m src.retention_brief
```

### Start the Flask application

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000
```

## 11. LLM and Policy Support

The project includes a deterministic mock LLM implementation for offline testing.

It avoids dependence on a paid external API or API key during the capstone demonstration.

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