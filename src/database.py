
from pathlib import Path
import sqlite3
import pandas as pd
import json

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CLEAN_DIR = DATA_DIR / "clean"
SQL_DIR = BASE_DIR / "sql"
REPORT_DIR = BASE_DIR / "reports"

DB_PATH = DATA_DIR / "tataplay.db"
QUERIES_PATH = SQL_DIR / "queries.sql"


def load_clean_tables(connection):
    """Load the three cleaned CSV files into SQLite."""

    tables = {
        "subscribers": CLEAN_DIR / "subscribers.csv",
        "recharges": CLEAN_DIR / "recharges.csv",
        "plans": CLEAN_DIR / "plans.csv",
    }

    for table_name, file_path in tables.items():
        if not file_path.exists():
            raise FileNotFoundError(f"Missing required file: {file_path}")

        df = pd.read_csv(file_path)

        df.to_sql(
            table_name,
            connection,
            if_exists="replace",
            index=False
        )

        print(f"Loaded {table_name}: {len(df)} rows")


def load_queries():
    """Read the four SQL queries using their QUERY markers."""

    if not QUERIES_PATH.exists():
        raise FileNotFoundError(f"Missing SQL file: {QUERIES_PATH}")

    content = QUERIES_PATH.read_text(encoding="utf-8")
    queries = {}

    current_name = None
    current_lines = []

    for line in content.splitlines():
        stripped = line.strip()

        if stripped.startswith("-- QUERY:"):
            if current_name and current_lines:
                queries[current_name] = "\n".join(current_lines).strip()

            current_name = stripped.replace("-- QUERY:", "").strip()
            current_lines = []
        elif current_name:
            current_lines.append(line)

    if current_name and current_lines:
        queries[current_name] = "\n".join(current_lines).strip()

    if set(queries) != {"Q1", "Q2", "Q3", "Q4"}:
        raise ValueError(
            f"Expected Q1, Q2, Q3 and Q4. Found: {list(queries)}"
        )

    return queries


def run_queries(connection):
    """Execute all four assignment queries and save their results."""

    queries = load_queries()
    results = {}

    for query_name, query in queries.items():
        result = pd.read_sql_query(query, connection)
        results[query_name] = result

        print(f"\n{'=' * 60}")
        print(f"{query_name} RESULT")
        print("=" * 60)
        print(result.to_string(index=False))

    return results


def verify_results(connection, results):
    """Check query results against assignment reference values."""

    checks = {}

    # Q1: Revenue by plan
    q1_expected = {
        "Premium": (1471199, 860.35, 339),
        "Standard": (1323622, 492.60, 559),
        "Standard HD": (1283471, 645.61, 407),
        "Premium Plus": (1262398, 1075.30, 228),
        "Basic": (782554, 326.61, 493),
        "Basic Lite": (334329, 224.83, 298),
    }

    q1 = results["Q1"]
    q1_actual = {}

    for _, row in q1.iterrows():
        q1_actual[row["plan_name"]] = (
            int(row["total_revenue"]),
            round(float(row["average_recharge"]), 2),
            int(row["unique_subscribers"])
        )

    checks["Q1_revenue_by_plan"] = q1_actual == q1_expected

    # Independent pandas groupby cross-check for Q1
    pandas_check = pd.read_sql_query(
        """
        SELECT
            p.plan_name,
            r.amount_inr,
            r.subscriber_id
        FROM recharges r
        INNER JOIN subscribers s
            ON r.subscriber_id = s.subscriber_id
        INNER JOIN plans p
            ON s.plan_id = p.plan_id
        WHERE r.status = 'success'
        """,
        connection
    )

    grouped = (
        pandas_check.groupby("plan_name")
        .agg(
            total_revenue=("amount_inr", "sum"),
            average_recharge=("amount_inr", "mean"),
            unique_subscribers=("subscriber_id", "nunique")
        )
    )

        # Compare every Pandas aggregation against the SQL Q1 result.
    sql_q1 = q1.set_index("plan_name").sort_index()
    pandas_q1 = grouped.sort_index()

    checks["Q1_pandas_groupby_crosscheck"] = (
        set(sql_q1.index) == set(pandas_q1.index)
        and all(
            int(sql_q1.loc[plan, "total_revenue"])
            == int(pandas_q1.loc[plan, "total_revenue"])
            and round(float(sql_q1.loc[plan, "average_recharge"]), 2)
            == round(float(pandas_q1.loc[plan, "average_recharge"]), 2)
            and int(sql_q1.loc[plan, "unique_subscribers"])
            == int(pandas_q1.loc[plan, "unique_subscribers"])
            for plan in sql_q1.index
        )
    )

    # Q2: Never successfully recharged
    q2 = results["Q2"]
    checks["Q2_total_never_recharged"] = len(q2) == 76
    checks["Q2_zero_tenure_count"] = (
        int((q2["tenure_months"] == 0).sum()) == 68
    )

    # Q3: Ranking within each city
    q3 = results["Q3"]

    rank_first_counts = (
        q3[q3["rank_value"] == 1]
        .groupby("city")
        .size()
        .to_dict()
    )

    expected_rank_first = {
        "Bengaluru": 10,
        "Chennai": 10,
        "Delhi": 5,
        "Hyderabad": 5,
        "Kolkata": 2,
        "Mumbai": 6,
        "Pune": 4,
    }

    row_number_first_counts = (
        q3[q3["row_number_value"] == 1]
        .groupby("city")
        .size()
        .to_dict()
    )

    checks["Q3_rank_first_counts"] = (
        rank_first_counts == expected_rank_first
    )
    checks["Q3_exactly_one_row_number_first_per_city"] = (
        row_number_first_counts == {city: 1 for city in expected_rank_first}
    )

    kolkata_top = q3[
        (q3["city"] == "Kolkata") &
        (q3["row_number_value"] <= 4)
    ].sort_values("row_number_value")

    expected_kolkata = [
        ("TP00074", 6876, 1, 1, 1),
        ("TP00917", 6876, 1, 1, 2),
        ("TP00143", 6582, 3, 2, 3),
        ("TP01355", 6582, 3, 2, 4),
    ]

    actual_kolkata = [
        (
            row["subscriber_id"],
            int(row["total_recharge"]),
            int(row["rank_value"]),
            int(row["dense_rank_value"]),
            int(row["row_number_value"])
        )
        for _, row in kolkata_top.iterrows()
    ]

    checks["Q3_kolkata_top_four"] = actual_kolkata == expected_kolkata

    # Q4: Running total for TP00010
    q4 = results["Q4"]

    checks["Q4_row_count"] = len(q4) == 5
    checks["Q4_final_running_total"] = (
        len(q4) > 0 and int(q4.iloc[-1]["running_total"]) == 2490
    )

    print("\n\nASSIGNMENT REFERENCE CHECKS")
    print("=" * 60)

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'CHECK'}")

    passed_count = sum(checks.values())
    print(f"\nChecks passed: {passed_count}/{len(checks)}")

    return checks


def save_report(results, checks):
    """Save SQL query results and verification checks."""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "sql_results.txt"

    with open(report_path, "w", encoding="utf-8") as report:
        for query_name, result in results.items():
            report.write(f"\n{'=' * 60}\n")
            report.write(f"{query_name} RESULT\n")
            report.write("=" * 60 + "\n")
            report.write(result.to_string(index=False))
            report.write("\n\n")

        report.write("\nASSIGNMENT REFERENCE CHECKS\n")
        report.write("=" * 60 + "\n")

        for name, passed in checks.items():
            report.write(
                f"{name}: {'PASS' if passed else 'CHECK'}\n"
            )

    json_path = REPORT_DIR / "sql_checks.json"
    json_path.write_text(
        json.dumps(checks, indent=4),
        encoding="utf-8"
    )

    print(f"\nSQL report saved: {report_path}")
    print(f"SQL checks saved: {json_path}")


def build_database():
    print("Building Part A SQLite database...")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as connection:
        load_clean_tables(connection)

        results = run_queries(connection)
        checks = verify_results(connection, results)

        # Confirm the database contains exactly the three required tables.
        tables = pd.read_sql_query(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            ORDER BY name
            """,
            connection
        )["name"].tolist()

        print("\nDatabase tables:", tables)

        if set(tables) != {"subscribers", "recharges", "plans"}:
            raise RuntimeError(
                f"Unexpected database tables found: {tables}"
            )

        save_report(results, checks)

    print(f"\nDatabase created successfully: {DB_PATH}")


if __name__ == "__main__":
    build_database()
