
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("Loading subscriber data...")

    subscribers = pd.read_csv(
        DATA_DIR / "clean_subscribers.csv"
    )

    features = pd.read_csv(
        DATA_DIR / "subscriber_features.csv"
    )

    # Join the target with the engineered features.
    data = features.merge(
        subscribers[
            ["subscriber_id", "next_cycle_recharge_inr"]
        ],
        on="subscriber_id",
        how="inner",
        validate="one_to_one"
    )

    # Remove records without a regression target.
    data["next_cycle_recharge_inr"] = pd.to_numeric(
        data["next_cycle_recharge_inr"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["next_cycle_recharge_inr"]
    ).copy()

    print("Available records:", len(data))

    # Select only information available at prediction time.
    feature_columns = [
        "city",
        "plan_id",
        "tenure_months",
        "age",
        "payment_mode",
        "auto_renew",
        "add_on_count",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
        "monthly_price_inr",
        "hd_included",
        "channel_count",
        "total_recharges",
        "successful_recharges",
        "total_recharge_amount",
        "average_recharge_amount",
        "failed_recharges",
        "recharge_success_rate",
        "days_since_last_recharge"
    ]

    X = data[feature_columns]
    y = data["next_cycle_recharge_inr"]

    categorical_columns = X.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(
            alpha=0.1,
            max_iter=20000
        )
    }

    results = []
    trained_models = {}

    print("\nTraining regression models...")

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        results.append({
            "model": name,
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4)
        })

        trained_models[name] = pipeline

        print(f"\n{name}")
        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("R2:", round(r2, 4))

    # Compare models using RMSE.
    comparison = pd.DataFrame(results).sort_values(
        by="RMSE",
        ascending=True
    )

    best_name = comparison.iloc[0]["model"]
    best_model = trained_models[best_name]

    # Save comparison.
    comparison.to_csv(
        OUTPUT_DIR / "revenue_regression_comparison.csv",
        index=False
    )

    # Save best model.
    joblib.dump(
        best_model,
        MODEL_DIR / "best_revenue_regression_model.joblib"
    )

    # Save test predictions.
    best_predictions = best_model.predict(X_test)

    prediction_results = pd.DataFrame({
        "actual_next_cycle_recharge": y_test.values,
        "predicted_next_cycle_recharge": best_predictions
    })

    prediction_results.to_csv(
        OUTPUT_DIR / "revenue_regression_predictions.csv",
        index=False
    )

    summary = {
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "best_model": best_name,
        "target": "next_cycle_recharge_inr",
        "comparison": comparison.to_dict(orient="records")
    }

    with open(
        OUTPUT_DIR / "revenue_regression_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 50)
    print("REGRESSION MODEL COMPARISON")
    print("=" * 50)

    print(comparison.to_string(index=False))

    print("\nBest model:", best_name)
    print("\nSaved regression model and evaluation outputs.")
    print("Regression completed successfully!")


if __name__ == "__main__":
    main()
