
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "processed" / "subscriber_features.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR

OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
MISS_CHURN_COST = 1200
UNNECESSARY_OFFER_COST = 300

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churned"


def make_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def make_pipeline(model):
    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", model),
    ])


def classification_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
    }


def prediction_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return (
        MISS_CHURN_COST * fn
        + UNNECESSARY_OFFER_COST * fp
    )


def choose_threshold(model, X_val, y_val):
    probabilities = model.predict_proba(X_val)[:, 1]
    rows = []

    for threshold in np.round(
        np.arange(0.10, 0.901, 0.05), 2
    ):
        predictions = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        rows.append({
            "threshold": float(threshold),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "cost_inr": int(
                MISS_CHURN_COST * fn
                + UNNECESSARY_OFFER_COST * fp
            ),
            **classification_metrics(y_val, predictions),
        })

    curve = pd.DataFrame(rows)
    best = curve.sort_values(
        ["cost_inr", "threshold"],
        ascending=[True, False],
    ).iloc[0]

    return float(best["threshold"]), curve


def evaluate_test(model, X_test, y_test, threshold):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        **classification_metrics(y_test, predictions),
        "cost_inr": int(
            MISS_CHURN_COST * fn
            + UNNECESSARY_OFFER_COST * fp
        ),
        "probabilities": probabilities,
        "predictions": predictions,
    }


def main():
    print("=" * 65)
    print("PART B: CHURN MODELLING")
    print("=" * 65)

    data = pd.read_csv(DATA_PATH)
    y = data[TARGET].astype(int)
    X = data[FEATURES].copy()

    # Exact required split order.
    X_remaining, X_test, y_remaining, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_remaining,
        y_remaining,
        test_size=0.25,
        stratify=y_remaining,
        random_state=RANDOM_STATE,
    )

    print("\n1. DATA SPLIT")
    for name, labels in [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test),
    ]:
        print(
            f"{name}: rows={len(labels)}, "
            f"churners={int(labels.sum())}"
        )

    # Leakage experiment: use the training partition only.
    print("\n2. LEAKAGE EXPERIMENT")

    
    original = pd.read_csv(DATA_PATH)

    # Recover leakage columns from the cleaned subscriber source.
    clean_subscribers = pd.read_csv(
        BASE_DIR / "data" / "clean" / "subscribers.csv"
    )

    leak_columns = [
        "closure_request_logged",
        "next_cycle_recharge_inr",
    ]

    leakage_data = original.merge(
        clean_subscribers[
            ["subscriber_id"] + leak_columns
        ],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )

    leak_features = FEATURES + leak_columns
    X_leak = leakage_data[leak_features]
    y_all = leakage_data[TARGET].astype(int)


    Xl_remaining, Xl_test, yl_remaining, yl_test = train_test_split(
        X_leak,
        y_all,
        test_size=0.20,
        stratify=y_all,
        random_state=RANDOM_STATE,
    )

    Xl_train, Xl_val, yl_train, yl_val = train_test_split(
        Xl_remaining,
        yl_remaining,
        test_size=0.25,
        stratify=yl_remaining,
        random_state=RANDOM_STATE,
    )

    # A separate preprocessor for leakage experiment, with the two
    # leakage columns assigned to their appropriate data types.
    leak_numeric = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leak_categorical = CATEGORICAL_FEATURES + [
        "closure_request_logged"
    ]

    leak_preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), leak_numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), leak_categorical),
    ])

    leak_model = Pipeline([
        ("preprocessor", leak_preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
        )),
    ])

    leak_model.fit(Xl_train, yl_train)
    leak_predictions = leak_model.predict(Xl_val)

    print("With leakage:", classification_metrics(
        yl_val, leak_predictions
    ))

    # No-leakage comparison using the same training/validation split.
    no_leak_model = make_pipeline(RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
    ))
    no_leak_model.fit(X_train, y_train)
    no_leak_predictions = no_leak_model.predict(X_val)

    print("Without leakage:", classification_metrics(
        y_val, no_leak_predictions
    ))

    # Preprocessing fit only on training rows.
    print("\n3. PREPROCESSING CHECK")
    preprocessor = make_preprocessor()
    transformed_train = preprocessor.fit_transform(X_train)
    transformed_val = preprocessor.transform(X_val)

    feature_names = preprocessor.get_feature_names_out()

    print("Transformed feature columns:", len(feature_names))
    print(
        "Learned age median:",
        preprocessor.named_transformers_["numeric"]
        .named_steps["imputer"].statistics_[1],
    )
    print(
        "Training tenure scaler mean:",
        preprocessor.named_transformers_["numeric"]
        .named_steps["scaler"].mean_[0],
    )
    print(
        "Missing values after preprocessing:",
        int(np.isnan(transformed_train.toarray()).sum())
        if hasattr(transformed_train, "toarray")
        else int(np.isnan(transformed_train).sum()),
    )

    # Baseline.
    print("\n4. BASELINE")
    baseline_predictions = np.zeros(len(y_val), dtype=int)
    baseline = classification_metrics(y_val, baseline_predictions)
    print("Majority baseline:", baseline)

    # Simple models.
    print("\n5. SIMPLE MODELS")

    simple_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
        ),
    }

    simple_results = []

    for name, estimator in simple_models.items():
        model = make_pipeline(estimator)
        model.fit(X_train, y_train)

        train_predictions = model.predict(X_train)
        val_predictions = model.predict(X_val)

        result = {
            "model": name,
            "train_accuracy": accuracy_score(
                y_train, train_predictions
            ),
            **classification_metrics(y_val, val_predictions),
        }
        simple_results.append(result)
        print(result)

    pd.DataFrame(simple_results).to_csv(
        OUTPUT_DIR / "simple_model_comparison.csv",
        index=False,
    )

    # Decision tree depth sweep.
    print("\n6. DECISION TREE DEPTH SWEEP")
    depth_results = []

    for depth in range(1, 11):
        model = make_pipeline(DecisionTreeClassifier(
            max_depth=depth,
            random_state=RANDOM_STATE,
        ))
        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        depth_results.append({
            "max_depth": depth,
            "train_accuracy": accuracy_score(
                y_train, train_pred
            ),
            "validation_f1": f1_score(
                y_val, val_pred, zero_division=0
            ),
        })

    depth_df = pd.DataFrame(depth_results)
    depth_df.to_csv(
        OUTPUT_DIR / "decision_tree_depth_sweep.csv",
        index=False,
    )
    print(depth_df.to_string(index=False))

    # Grid search: logistic regression.
    print("\n7. LOGISTIC REGRESSION GRID SEARCH")
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    lr_search = GridSearchCV(
        make_pipeline(LogisticRegression(max_iter=1000)),
        {"model__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        return_train_score=True,
    )
    lr_search.fit(X_train, y_train)

    print("LR best parameters:", lr_search.best_params_)
    print("LR mean CV F1:", lr_search.best_score_)
    print(
        "LR CV standard deviation:",
        lr_search.cv_results_["std_test_score"][
            lr_search.best_index_
        ],
    )

    # Grid search: random forest.
    print("\n8. RANDOM FOREST GRID SEARCH")
    rf_search = GridSearchCV(
        make_pipeline(RandomForestClassifier(
            random_state=RANDOM_STATE,
        )),
        {
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        return_train_score=True,
    )
    rf_search.fit(X_train, y_train)

    print("RF best parameters:", rf_search.best_params_)
    print("RF mean CV F1:", rf_search.best_score_)
    print(
        "RF CV standard deviation:",
        rf_search.cv_results_["std_test_score"][
            rf_search.best_index_
        ],
    )

    # Validation cost curves and thresholds.
    print("\n9. VALIDATION COST-BASED THRESHOLDS")
    tuned_models = {
        "Logistic Regression": lr_search.best_estimator_,
        "Random Forest": rf_search.best_estimator_,
    }

    thresholds = {}
    validation_costs = {}

    for name, model in tuned_models.items():
        threshold, curve = choose_threshold(
            model, X_val, y_val
        )
        thresholds[name] = threshold

        curve.to_csv(
            OUTPUT_DIR / (
                name.lower().replace(" ", "_")
                + "_validation_thresholds.csv"
            ),
            index=False,
        )

        best_row = curve[curve["threshold"] == threshold].iloc[0]
        validation_costs[name] = int(best_row["cost_inr"])

        print(
            name,
            "threshold=", threshold,
            "validation cost INR=", validation_costs[name],
        )

    # Select model using validation cost only.
    selected_name = min(
        validation_costs,
        key=validation_costs.get,
    )
    selected_model = tuned_models[selected_name]
    selected_threshold = thresholds[selected_name]

    print("\nSelected using validation cost:", selected_name)
    print("Selected threshold:", selected_threshold)

    # Final test evaluation, once, after selection.
    print("\n10. FINAL TEST EVALUATION")
    test_results = {}

    for name, model in tuned_models.items():
        result = evaluate_test(
            model, X_test, y_test, thresholds[name]
        )
        test_results[name] = result

        printable = {
            key: value
            for key, value in result.items()
            if key not in ["probabilities", "predictions"]
        }
        print(name, printable)

    # No-action and offer-everyone cost references.
    no_action_cost = int(y_test.sum() * MISS_CHURN_COST)
    offer_everyone_cost = int(
        (len(y_test) - y_test.sum()) * UNNECESSARY_OFFER_COST
    )

    print("No-action test cost INR:", no_action_cost)
    print("Offer-everyone test cost INR:", offer_everyone_cost)

    # Save selected pipeline.
    model_path = OUTPUT_DIR / "churn_model.joblib"
    joblib.dump(selected_model, model_path)

    reloaded_model = joblib.load(model_path)
    before = selected_model.predict(X_test)
    after = reloaded_model.predict(X_test)

    print(
        "Reloaded model predictions identical:",
        bool(np.array_equal(before, after)),
    )

    # Required test score output: one row per test subscriber.
    selected_test = test_results[selected_name]
    scores = pd.DataFrame({
        "subscriber_id": data.loc[X_test.index, "subscriber_id"].values,
        "churn_probability": selected_test["probabilities"],
        "churned": selected_test["predictions"],
    })

    scores.to_csv(
        OUTPUT_DIR / "test_scores.csv",
        index=False,
    )

    # Feature importance for the selected model if RF.
    if selected_name == "Random Forest":
        fitted_preprocessor = selected_model.named_steps["preprocessor"]
        fitted_rf = selected_model.named_steps["model"]

        importance = pd.DataFrame({
            "feature": fitted_preprocessor.get_feature_names_out(),
            "importance": fitted_rf.feature_importances_,
        }).sort_values("importance", ascending=False)

        importance.to_csv(
            OUTPUT_DIR / "feature_importances.csv",
            index=False,
        )
        print("\nTop five feature importances:")
        print(importance.head(5).to_string(index=False))

    # Logistic regression coefficients for interpretation.
    fitted_lr = lr_search.best_estimator_
    lr_coefficients = pd.DataFrame({
        "feature": fitted_lr.named_steps[
            "preprocessor"
        ].get_feature_names_out(),
        "coefficient": fitted_lr.named_steps[
            "model"
        ].coef_[0],
    }).sort_values("coefficient", ascending=False)

    lr_coefficients.to_csv(
        OUTPUT_DIR / "logistic_regression_coefficients.csv",
        index=False,
    )

    print("\nLargest positive LR coefficients:")
    print(lr_coefficients.head(5).to_string(index=False))
    print("\nLargest negative LR coefficients:")
    print(lr_coefficients.tail(5).to_string(index=False))

    summary = {
        "split_sizes": {
            "train": len(X_train),
            "validation": len(X_val),
            "test": len(X_test),
        },
        "selected_model": selected_name,
        "selected_threshold": selected_threshold,
        "validation_costs_inr": validation_costs,
        "test_results": {
            name: {
                key: value
                for key, value in result.items()
                if key not in ["probabilities", "predictions"]
            }
            for name, result in test_results.items()
        },
        "no_action_test_cost_inr": no_action_cost,
        "offer_everyone_test_cost_inr": offer_everyone_cost,
        "test_score_rows": len(scores),
        "model_path": str(model_path),
    }

    with open(
        OUTPUT_DIR / "churn_training_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    print("\nAll Part B modelling outputs saved.")
    print("Model:", model_path)
    print("Test scores:", OUTPUT_DIR / "test_scores.csv")


if __name__ == "__main__":
    main()
