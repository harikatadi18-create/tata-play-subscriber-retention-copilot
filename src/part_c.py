from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso


# ---------------------------------------------------------
# 0. PATHS AND INPUTS
# ---------------------------------------------------------

Path("outputs").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

subscribers = pd.read_csv("data/clean/subscribers.csv")

scores = pd.read_csv("outputs/test_scores.csv")

print("\nPART C — SUBSCRIBER SEGMENTATION AND REVENUE ANALYSIS")
print("=" * 65)


# ---------------------------------------------------------
# 1. K-MEANS EVALUATION
# ---------------------------------------------------------

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X_cluster = subscribers[cluster_features].copy()

if X_cluster.isna().any().any():
    raise ValueError("Missing values found in clustering features.")

cluster_scaler = StandardScaler()
X_scaled = cluster_scaler.fit_transform(X_cluster)

k_results = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    inertia = model.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    k_results.append({
        "K": k,
        "inertia": inertia,
        "silhouette": silhouette
    })

    print(
        f"K={k}: Inertia={inertia:.2f}, "
        f"Silhouette={silhouette:.4f}"
    )

pd.DataFrame(k_results).to_csv(
    "outputs/kmeans_evaluation.csv",
    index=False
)

# Final K selected using elbow, silhouette and business interpretability.
FINAL_K = 4

kmeans = KMeans(
    n_clusters=FINAL_K,
    n_init=10,
    random_state=42
)

cluster_ids = kmeans.fit_predict(X_scaled)

# Cluster IDs are arbitrary labels, not rankings.
segment_names = {
    0: "Value Regulars",
    1: "Loyal Engaged",
    2: "Premium",
    3: "At-Risk Newcomers"
}

segments = pd.DataFrame({
    "subscriber_id": subscribers["subscriber_id"],
    "segment_id": cluster_ids
})

segments["segment_name"] = segments["segment_id"].map(segment_names)

segments.to_csv("outputs/segments.csv", index=False)


# ---------------------------------------------------------
# 2. SEGMENT PROFILES
# ---------------------------------------------------------

profile_data = subscribers[
    [
        "subscriber_id",
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr",
        "churned"
    ]
].copy()

profile_data["segment_id"] = cluster_ids

profiles = (
    profile_data
    .groupby("segment_id")
    .agg(
        subscriber_count=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean")
    )
    .reset_index()
)

profiles["segment_name"] = profiles["segment_id"].map(segment_names)
profiles["churn_rate_percent"] = profiles["churn_rate"] * 100

profiles.to_csv("outputs/segment_profiles.csv", index=False)

print("\nSEGMENT PROFILES")
print(profiles.round(2).to_string(index=False))


# ---------------------------------------------------------
# 3. NEW SUBSCRIBER CENTROID ASSIGNMENT
# ---------------------------------------------------------

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = cluster_scaler.transform(new_subscriber[cluster_features])

distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

nearest_cluster = int(np.argmin(distances))
predicted_cluster = int(kmeans.predict(new_scaled)[0])

print("\nNEW SUBSCRIBER CENTROID DISTANCES")

for cluster_id, distance in enumerate(distances):
    print(
        f"Cluster {cluster_id} "
        f"({segment_names[cluster_id]}): {distance:.4f}"
    )

print("Nearest cluster:", nearest_cluster)
print("KMeans predict:", predicted_cluster)
print("Assignment agrees:", nearest_cluster == predicted_cluster)

if nearest_cluster != predicted_cluster:
    raise AssertionError("Centroid assignment does not match KMeans prediction.")


# ---------------------------------------------------------
# 4. CORRELATION AND MULTICOLLINEARITY
# ---------------------------------------------------------

usage_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[usage_features].corr()

correlation_matrix.to_csv("outputs/usage_correlation_matrix.csv")

high_correlations = []

for i in range(len(usage_features)):
    for j in range(i + 1, len(usage_features)):
        feature_a = usage_features[i]
        feature_b = usage_features[j]
        value = correlation_matrix.loc[feature_a, feature_b]

        if abs(value) > 0.90:
            high_correlations.append({
                "feature_1": feature_a,
                "feature_2": feature_b,
                "correlation": value
            })

high_corr_df = pd.DataFrame(high_correlations)

high_corr_df.to_csv("outputs/usage_correlations.csv", index=False)

print("\nCORRELATIONS ABOVE 0.90")
print(high_corr_df.round(4).to_string(index=False))


# ---------------------------------------------------------
# 5. SPEND REGRESSION DATA
# ---------------------------------------------------------

regression_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

active = subscribers[subscribers["churned"] == 0].copy()

X = active[regression_features]
y = active["next_cycle_recharge_inr"]

if X.isna().any().any() or y.isna().any():
    raise ValueError("Missing values found in spend regression data.")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nREGRESSION DATA")
print("Active subscribers:", len(active))
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# ---------------------------------------------------------
# 6. LINEAR, RIDGE AND LASSO MODELS
# ---------------------------------------------------------

alpha_grid = {
    "model__alpha": [
        0.001, 0.01, 0.1, 0.5, 1,
        2, 3, 10, 30, 100
    ]
}

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

ridge_search = GridSearchCV(
    ridge_pipeline,
    param_grid=alpha_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_search = GridSearchCV(
    lasso_pipeline,
    param_grid=alpha_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

linear_pipeline.fit(X_train, y_train)
ridge_search.fit(X_train, y_train)
lasso_search.fit(X_train, y_train)

best_ridge = ridge_search.best_estimator_
best_lasso = lasso_search.best_estimator_

models = {
    "Linear Regression": linear_pipeline,
    "Ridge": best_ridge,
    "Lasso": best_lasso
}

comparison = []

for name, model in models.items():
    predictions = model.predict(X_test)

    comparison.append({
        "model": name,
        "test_r2": r2_score(y_test, predictions),
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": np.sqrt(mean_squared_error(y_test, predictions))
    })

comparison_df = pd.DataFrame(comparison)

comparison_df["best_alpha"] = [
    "N/A",
    ridge_search.best_params_["model__alpha"],
    lasso_search.best_params_["model__alpha"]
]

comparison_df["mean_cv_r2"] = [
    "N/A",
    ridge_search.best_score_,
    lasso_search.best_score_
]

comparison_df.to_csv(
    "outputs/spend_model_comparison.csv",
    index=False
)

print("\nSPEND MODEL COMPARISON")
print(comparison_df.round(4).to_string(index=False))

print("\nRIDGE BEST ALPHA:", ridge_search.best_params_["model__alpha"])
print("RIDGE MEAN CV R2:", round(ridge_search.best_score_, 4))

print("\nLASSO BEST ALPHA:", lasso_search.best_params_["model__alpha"])
print("LASSO MEAN CV R2:", round(lasso_search.best_score_, 4))

joblib.dump(
    best_ridge,
    "outputs/best_ridge_spend_model.joblib"
)


# ---------------------------------------------------------
# 7. LASSO COEFFICIENTS
# ---------------------------------------------------------

lasso_coefficients = pd.DataFrame({
    "feature": regression_features,
    "coefficient": best_lasso.named_steps["model"].coef_
})

lasso_coefficients.to_csv(
    "outputs/lasso_coefficients.csv",
    index=False
)

print("\nLASSO COEFFICIENTS")
print(lasso_coefficients.round(6).to_string(index=False))

zero_features = lasso_coefficients.loc[
    np.isclose(lasso_coefficients["coefficient"], 0.0),
    "feature"
].tolist()

print("Exactly zero Lasso features:", zero_features)


# ---------------------------------------------------------
# 8. COEFFICIENT STABILITY
# ---------------------------------------------------------

stability_results = {
    "Linear Regression": [],
    "Ridge alpha=30": []
}

for random_state in range(5):
    sample_X = X_train.sample(
        frac=0.80,
        random_state=random_state
    )

    sample_y = y_train.loc[sample_X.index]

    linear_sample = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    ridge_sample = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    linear_sample.fit(sample_X, sample_y)
    ridge_sample.fit(sample_X, sample_y)

    feature_index = regression_features.index(
        "hours_watched_per_week"
    )

    stability_results["Linear Regression"].append(
        linear_sample.named_steps["model"].coef_[feature_index]
    )

    stability_results["Ridge alpha=30"].append(
        ridge_sample.named_steps["model"].coef_[feature_index]
    )

stability_summary = []

for model_name, coefficients in stability_results.items():
    stability_summary.append({
        "model": model_name,
        "coefficient_values": json.dumps(
            [round(float(x), 6) for x in coefficients]
        ),
        "coefficient_std": np.std(coefficients, ddof=0)
    })

stability_df = pd.DataFrame(stability_summary)

stability_df.to_csv(
    "outputs/coefficient_stability.csv",
    index=False
)

print("\nCOEFFICIENT STABILITY")
print(stability_df.to_string(index=False))


# ---------------------------------------------------------
# 9. REVENUE AT RISK — PART B TEST SUBSCRIBERS
# ---------------------------------------------------------

if len(scores) != 480:
    raise ValueError(
        f"Expected 480 Part B test subscribers, found {len(scores)}."
    )

priority = (
    scores[["subscriber_id", "churn_probability"]]
    .merge(
        subscribers[
            ["subscriber_id", *regression_features, "churned"]
        ],
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )
    .merge(
        segments[["subscriber_id", "segment_name"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )
)

if priority["churned"].isna().any():
    raise ValueError("Some test subscribers have no actual churn label.")

if priority["segment_name"].isna().any():
    raise ValueError("Some test subscribers have no segment assignment.")

# Predict recharge for all test subscribers, including churners.
priority["predicted_next_recharge_inr"] = best_ridge.predict(
    priority[regression_features]
)

priority["revenue_at_risk_inr"] = (
    priority["churn_probability"]
    * priority["predicted_next_recharge_inr"]
)

priority = priority.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

priority = priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

actual_churners = int(priority["churned"].sum())

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print(priority.round(2).to_string(index=False))

print("\nREVENUE AT RISK — TOP 15")
print(
    "INR",
    round(priority["revenue_at_risk_inr"].sum(), 2)
)

print("Actual churners in top 15:", actual_churners)

if len(priority) != 15:
    raise AssertionError("Priority output must contain exactly 15 rows.")

if priority.isna().any().any():
    raise AssertionError("Priority output contains missing values.")

if actual_churners < 9:
    raise AssertionError(
        "Priority list does not meet the minimum of 9 actual churners."
    )


# ---------------------------------------------------------
# 10. FINAL VALIDATION
# ---------------------------------------------------------

assert len(segments) == 2400
assert segments["subscriber_id"].is_unique
assert segments["segment_name"].notna().all()

assert len(profiles) == 4
assert nearest_cluster == predicted_cluster

assert len(priority.columns) == 6
assert priority["subscriber_id"].is_unique

print("\n" + "=" * 65)
print("PART C PIPELINE COMPLETED SUCCESSFULLY")
print("Generated segmentation, regression and priority outputs.")
print("=" * 65)
