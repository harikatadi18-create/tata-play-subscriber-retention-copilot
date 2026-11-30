
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, text

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

DB_PATH = PROCESSED_DIR / "tata_play.db"
engine = create_engine(f"sqlite:///{DB_PATH}")


def load_table(file_path, table_name):
    df = pd.read_csv(file_path)
    df.to_sql(
        table_name,
        engine,
        if_exists="replace",
        index=False
    )
    print(f"Loaded {table_name}: {len(df)} rows")


def build_database():
    print("Building SQLite database...")

    load_table(
        PROCESSED_DIR / "clean_subscribers.csv",
        "subscribers"
    )

    load_table(
        PROCESSED_DIR / "clean_recharges.csv",
        "recharges"
    )

    load_table(
        PROCESSED_DIR / "subscriber_features.csv",
        "subscriber_features"
    )

    load_table(RAW_DIR / "plans.csv", "plans")
    load_table(RAW_DIR / "tickets.csv", "tickets")
    load_table(RAW_DIR / "few_shot_examples.csv", "few_shot_examples")
    load_table(RAW_DIR / "policy_eval.csv", "policy_eval")

    queries = {
        "Subscriber count by city": """
            SELECT city, COUNT(*) AS subscriber_count
            FROM subscribers
            GROUP BY city
            ORDER BY subscriber_count DESC
        """,

        "Churn count by plan": """
            SELECT plan_id,
                   COUNT(*) AS total_subscribers,
                   SUM(churned) AS churned_subscribers
            FROM subscribers
            GROUP BY plan_id
            ORDER BY plan_id
        """,

        "Recharge count by status": """
            SELECT status, COUNT(*) AS recharge_count
            FROM recharges
            GROUP BY status
        """,

        "Support tickets by category": """
            SELECT true_category, COUNT(*) AS ticket_count
            FROM tickets
            GROUP BY true_category
            ORDER BY ticket_count DESC
        """
    }

    report_path = BASE_DIR / "reports" / "sql_results.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as report:
        for title, query in queries.items():
            result = pd.read_sql_query(text(query), engine)

            print(f"\n{title}")
            print(result.to_string(index=False))

            report.write(f"\n{title}\n")
            report.write(result.to_string(index=False))
            report.write("\n\n")

    print("\nSQLite database created:", DB_PATH)
    print("SQL results saved:", report_path)


if __name__ == "__main__":
    build_database()
