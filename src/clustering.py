
from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "subscriber_features.csv"
OUTPUT_DIR = ROOT / "outputs"
PROCESSED_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading subscriber features...")
    df = pd.read_csv(DATA_PATH)

    # Select numerical features useful for customer segmentation.
    selected_features = [
        "tenure_months",
        "monthly_price_inr",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "support_calls_90d",
        "total_recharges",
        "failed_recharges",
        "recharge_success_rate",
        "days_since_last_recharge",
    ]

    X = df[selected_features].copy()
    X = X.fillna(X.median())

    print("Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Training K-means model...")
    model = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    df["customer_segment"] = model.fit_predict(X_scaled)

    # Save subscriber-level segment assignments.
    segment_path = PROCESSED_DIR / "subscriber_segments.csv"
    df.to_csv(segment_path, index=False)

    # Create segment profiles using original feature values.
    profile_columns = selected_features + ["churned"]

    profiles = (
        df.groupby("customer_segment")[profile_columns]
        .mean()
        .round(2)
    )

    profiles["subscriber_count"] = (
        df.groupby("customer_segment").size()
    )

    profiles["churn_rate_percent"] = (
        df.groupby("customer_segment")["churned"].mean() * 100
    ).round(2)

    profiles_path = OUTPUT_DIR / "cluster_profiles.csv"
    profiles.to_csv(profiles_path)

    # Save clustering summary.
    summary = {
        "algorithm": "K-Means",
        "number_of_clusters": 4,
        "number_of_subscribers": len(df),
        "features_used": selected_features,
        "cluster_sizes": {
            str(int(k)): int(v)
            for k, v in df["customer_segment"].value_counts().sort_index().items()
        },
        "profile_file": str(profiles_path.relative_to(ROOT)),
        "segment_file": str(segment_path.relative_to(ROOT)),
    }

    summary_path = OUTPUT_DIR / "clustering_summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # Visualize two original features for a simple segment comparison.
    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        df["tenure_months"],
        df["monthly_price_inr"],
        c=df["customer_segment"],
        alpha=0.65
    )
    plt.xlabel("Tenure (months)")
    plt.ylabel("Monthly Plan Price (INR)")
    plt.title("Tata Play Subscriber Segments")
    plt.colorbar(scatter, label="Customer Segment")
    plt.tight_layout()

    chart_path = OUTPUT_DIR / "customer_segments.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()

    print("\nCluster profiles:")
    print(profiles)
    print("\nSaved subscriber segments:", segment_path)
    print("Saved cluster profiles:", profiles_path)
    print("Saved visualization:", chart_path)
    print("\nK-means clustering completed successfully!")


if __name__ == "__main__":
    main()
