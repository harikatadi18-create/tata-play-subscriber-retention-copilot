
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def train_models():
    print("Loading subscriber features...")

    df = pd.read_csv(DATA_DIR / "subscriber_features.csv")

    # Target variable
    y = df["churned"]

    # Remove identifiers, target and unavailable raw date
    X = df.drop(
        columns=[
            "subscriber_id",
            "churned",
            "last_recharge_date"
        ]
    )

    # Identify categorical and numerical columns
    categorical_columns = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # Preprocessing pipelines
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    # Split data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    results = []
    best_auc = -1
    best_model = None
    best_name = None

    for name, classifier in models.items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1_score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(y_test, probabilities)
        }

        results.append(metrics)

        print("\nMetrics:")
        for metric, value in metrics.items():
            if metric != "model":
                print(f"{metric}: {value:.4f}")

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))

        print("\nClassification Report:")
        print(classification_report(
            y_test, predictions, zero_division=0
        ))

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_model = pipeline
            best_name = name

    # Save model comparison
    results_df = pd.DataFrame(results)
    results_df.to_csv(
        OUTPUT_DIR / "churn_model_comparison.csv",
        index=False
    )

    # Save best model
    joblib.dump(
        best_model,
        MODEL_DIR / "best_churn_model.joblib"
    )

    summary = {
        "best_model": best_name,
        "best_roc_auc": float(best_auc),
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "target_distribution": {
            str(k): int(v)
            for k, v in y.value_counts().items()
        }
    }

    with open(
        OUTPUT_DIR / "churn_training_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    print("\nBest model:", best_name)
    print("Saved model:", MODEL_DIR / "best_churn_model.joblib")
    print("Training completed successfully!")


if __name__ == "__main__":
    train_models()
