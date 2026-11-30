
from pathlib import Path

import pandas as pd
from flask import Flask, request, render_template_string

from src.rag_engine import PolicyRAG


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"

# Load the RAG policy engine once.
rag = PolicyRAG()
rag.load_documents()


# --------------------------------------------------
# DATA LOADING FUNCTIONS
# --------------------------------------------------

def load_csv(filename):

    path = OUTPUT_DIR / filename

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


def load_subscribers():

    return load_csv("revenue_risk_subscribers.csv")


def load_clusters():

    return load_csv("cluster_profiles.csv")


def load_tickets():

    return load_csv("processed_tickets.csv")


def load_retention():

    return load_csv("retention_recommendations.csv")


def format_inr(value):

    return "₹{:,.2f}".format(float(value))


# --------------------------------------------------
# BASE HTML TEMPLATE
# --------------------------------------------------

BASE_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">

<head>

    <meta charset="UTF-8">

    <meta name="viewport"
          content="width=device-width, initial-scale=1.0">

    <title>{{ title }} | Tata Play Copilot</title>

    <style>

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: Arial, sans-serif;
            background: #f4f6fb;
            color: #20243a;
        }

        .sidebar {
            position: fixed;
            width: 240px;
            height: 100vh;
            background: #171b35;
            color: white;
            padding: 28px 18px;
        }

        .brand {
            font-size: 21px;
            font-weight: bold;
            margin-bottom: 35px;
        }

        .brand span {
            color: #ffb52e;
        }

        .sidebar a {
            display: block;
            color: #d5d8e8;
            text-decoration: none;
            padding: 13px 15px;
            margin: 7px 0;
            border-radius: 8px;
        }

        .sidebar a:hover {
            background: #303858;
            color: white;
        }

        .main {
            margin-left: 240px;
            padding: 30px;
        }

        .topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 30px;
        }

        .topbar h1 {
            font-size: 26px;
        }

        .subtitle {
            color: #777f96;
            margin-top: 7px;
        }

        .cards {
            display: grid;
            grid-template-columns:
                repeat(auto-fit, minmax(190px, 1fr));
            gap: 18px;
            margin-bottom: 28px;
        }

        .card {
            background: white;
            padding: 23px;
            border-radius: 12px;
            box-shadow: 0 3px 15px rgba(0,0,0,0.04);
        }

        .card h3 {
            font-size: 14px;
            color: #777f96;
            margin-bottom: 15px;
        }

        .card .value {
            font-size: 25px;
            font-weight: bold;
        }

        .section {
            background: white;
            padding: 24px;
            border-radius: 12px;
            margin-bottom: 25px;
            box-shadow: 0 3px 15px rgba(0,0,0,0.04);
        }

        .section h2 {
            font-size: 19px;
            margin-bottom: 18px;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }

        th, td {
            text-align: left;
            padding: 13px 10px;
            border-bottom: 1px solid #edf0f5;
        }

        th {
            background: #f7f8fc;
            color: #555d75;
        }

        .risk {
            padding: 5px 10px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: bold;
        }

        .High {
            background: #ffe4e4;
            color: #c0392b;
        }

        .Medium {
            background: #fff0cf;
            color: #986600;
        }

        .Low {
            background: #dcf7e8;
            color: #18834a;
        }

        input, textarea, select {
            width: 100%;
            padding: 12px;
            border: 1px solid #dce0e9;
            border-radius: 7px;
            margin: 10px 0 16px;
            font-size: 14px;
        }

        button {
            background: #252d59;
            color: white;
            padding: 12px 20px;
            border: none;
            border-radius: 7px;
            cursor: pointer;
        }

        button:hover {
            background: #3a4782;
        }

        .answer {
            background: #f1f4ff;
            border-left: 4px solid #4558a5;
            padding: 18px;
            margin-top: 20px;
            border-radius: 7px;
            line-height: 1.6;
        }

        .muted {
            color: #777f96;
            font-size: 13px;
        }

        .bar-row {
            margin: 17px 0;
        }

        .bar-label {
            display: flex;
            justify-content: space-between;
            margin-bottom: 7px;
            font-size: 13px;
        }

        .bar {
            height: 11px;
            background: #e9ecf5;
            border-radius: 20px;
            overflow: hidden;
        }

        .bar-fill {
            height: 100%;
            background: #5366b1;
            border-radius: 20px;
        }

        .empty {
            color: #777f96;
            padding: 20px;
        }

        @media(max-width: 800px) {

            .sidebar {
                position: static;
                width: 100%;
                height: auto;
            }

            .sidebar a {
                display: inline-block;
            }

            .main {
                margin-left: 0;
                padding: 18px;
            }

            table {
                display: block;
                overflow-x: auto;
            }
        }

    </style>

</head>

<body>

    <aside class="sidebar">

        <div class="brand">
            TATA <span>PLAY</span>
        </div>

        <a href="/">Dashboard</a>

        <a href="/subscribers">Subscribers</a>

        <a href="/copilot">Support Copilot</a>

        <a href="/tickets">Ticket Management</a>

        <a href="/retention">Retention</a>

    </aside>


    <main class="main">

        <div class="topbar">

            <div>
                <h1>{{ title }}</h1>
                <p class="subtitle">
                    Subscriber Retention & Support Copilot
                </p>
            </div>

            <div class="muted">
                AI-Powered Analytics
            </div>

        </div>

        {{ content|safe }}

    </main>

</body>
</html>
"""


def render_page(title, content, **context):

    return render_template_string(
        BASE_TEMPLATE,
        title=title,
        content=render_template_string(
            content,
            **context
        )
    )


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------


@app.route("/")
def dashboard():

    subscribers = load_subscribers()
    clusters = load_clusters()
    tickets = load_tickets()
    retention = load_retention()

    total = len(subscribers)

    high_risk = 0
    medium_risk = 0
    low_risk = 0

    total_revenue = 0
    revenue_at_risk = 0

    if not subscribers.empty:

        high_risk = int(
            (subscribers["risk_category"] == "High").sum()
        )

        medium_risk = int(
            (subscribers["risk_category"] == "Medium").sum()
        )

        low_risk = int(
            (subscribers["risk_category"] == "Low").sum()
        )

        total_revenue = subscribers["monthly_price_inr"].sum()

        revenue_at_risk = subscribers[
            "expected_revenue_at_risk"
        ].sum()

    risk_data = [
        {"label": "High", "count": high_risk},
        {"label": "Medium", "count": medium_risk},
        {"label": "Low", "count": low_risk}
    ]

    cluster_labels = []
    cluster_counts = []
    cluster_churn_rates = []

    if not clusters.empty:

        cluster_labels = [
            f"Segment {int(x)}"
            for x in clusters["customer_segment"]
        ]

        cluster_counts = [
            int(x)
            for x in clusters["subscriber_count"]
        ]

        cluster_churn_rates = [
            float(x)
            for x in clusters["churn_rate_percent"]
        ]

    content = """
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

    <div class="cards">

        <div class="card">
            <h3>Total Subscribers</h3>
            <div class="value">{{ total }}</div>
        </div>

        <div class="card">
            <h3>High Risk Subscribers</h3>
            <div class="value">{{ high_risk }}</div>
        </div>

        <div class="card">
            <h3>Monthly Revenue</h3>
            <div class="value">{{ revenue }}</div>
        </div>

        <div class="card">
            <h3>Expected Revenue at Risk</h3>
            <div class="value">{{ risk_revenue }}</div>
        </div>

        <div class="card">
            <h3>Processed Tickets</h3>
            <div class="value">{{ ticket_count }}</div>
        </div>

        <div class="card">
            <h3>Retention Recommendations</h3>
            <div class="value">{{ retention_count }}</div>
        </div>

    </div>


    <div style="
        display:grid;
        grid-template-columns:repeat(auto-fit,minmax(280px,1fr));
        gap:20px;
    ">

        <div class="section">

            <h2>Churn Risk Distribution</h2>

            <canvas id="riskChart"></canvas>

        </div>


        <div class="section">

            <h2>Customer Segment Distribution</h2>

            <canvas id="segmentChart"></canvas>

        </div>

    </div>


    <div class="section">

        <h2>Customer Segment Analysis</h2>

        <table>

            <tr>
                <th>Segment</th>
                <th>Subscribers</th>
                <th>Average Tenure</th>
                <th>Churn Rate</th>
            </tr>

            {% for row in clusters %}

            <tr>
                <td>Segment {{ row.customer_segment }}</td>
                <td>{{ row.subscriber_count }}</td>
                <td>{{ row.tenure_months }} months</td>
                <td>{{ row.churn_rate_percent }}%</td>
            </tr>

            {% endfor %}

        </table>

    </div>


    <script>

        const riskData = {{ risk_data | tojson }};

        const clusterLabels = {{ cluster_labels | tojson }};

        const clusterCounts = {{ cluster_counts | tojson }};

        const clusterChurnRates = {{ cluster_churn_rates | tojson }};


        // Churn risk doughnut chart

        new Chart(document.getElementById("riskChart"), {

            type: "doughnut",

            data: {

                labels: riskData.map(item => item.label),

                datasets: [{

                    data: riskData.map(item => item.count),

                    backgroundColor: [
                        "#e85d75",
                        "#f4bd50",
                        "#42b883"
                    ],

                    borderWidth: 2

                }]

            },

            options: {

                responsive: true,

                plugins: {

                    legend: {
                        position: "bottom"
                    }

                }

            }

        });


        // Customer segment bar chart

        new Chart(document.getElementById("segmentChart"), {

            type: "bar",

            data: {

                labels: clusterLabels,

                datasets: [{

                    label: "Subscribers",

                    data: clusterCounts,

                    backgroundColor: "#5366b1",

                    borderRadius: 7

                }]

            },

            options: {

                responsive: true,

                plugins: {

                    legend: {
                        display: false
                    }

                },

                scales: {

                    y: {
                        beginAtZero: true
                    }

                }

            }

        });

    </script>
    """

    return render_page(
        "Dashboard",
        content,
        total=total,
        high_risk=high_risk,
        revenue=format_inr(total_revenue),
        risk_revenue=format_inr(revenue_at_risk),
        ticket_count=len(tickets),
        retention_count=len(retention),
        risk_data=risk_data,
        cluster_labels=cluster_labels,
        cluster_counts=cluster_counts,
        cluster_churn_rates=cluster_churn_rates,
        clusters=(
            clusters.round(2).to_dict("records")
            if not clusters.empty else []
        )
    )

# --------------------------------------------------
# SUBSCRIBER ANALYTICS
# --------------------------------------------------

@app.route("/subscribers")
def subscribers_page():

    subscribers = load_subscribers()

    search = request.args.get("search", "").strip()
    risk_filter = request.args.get("risk", "").strip()

    if not subscribers.empty:

        if search:

            subscribers = subscribers[
                subscribers["subscriber_id"]
                .astype(str)
                .str.contains(search, case=False, na=False)
            ]

        if risk_filter in ["High", "Medium", "Low"]:

            subscribers = subscribers[
                subscribers["risk_category"] == risk_filter
            ]

        subscribers = subscribers.head(100)

    records = (
        subscribers[
            [
                "subscriber_id",
                "city",
                "plan_name",
                "tenure_months",
                "predicted_churn_probability",
                "expected_revenue_at_risk",
                "risk_category"
            ]
        ].to_dict("records")
        if not subscribers.empty else []
    )

    content = """
    <div class="section">

        <h2>Subscriber Search</h2>

        <form method="GET">

            <input
                type="text"
                name="search"
                placeholder="Search Subscriber ID"
                value="{{ search }}"
            >

            <select name="risk">

                <option value="">All Risk Categories</option>

                <option value="High">High Risk</option>

                <option value="Medium">Medium Risk</option>

                <option value="Low">Low Risk</option>

            </select>

            <button type="submit">Search Subscribers</button>

        </form>

    </div>


    <div class="section">

        <h2>Subscriber Records (Maximum 100 shown)</h2>

        <table>

            <tr>
                <th>Subscriber ID</th>
                <th>City</th>
                <th>Plan</th>
                <th>Tenure</th>
                <th>Churn Probability</th>
                <th>Revenue at Risk</th>
                <th>Risk</th>
            </tr>

            {% for row in records %}

            <tr>

                <td>{{ row.subscriber_id }}</td>

                <td>{{ row.city }}</td>

                <td>{{ row.plan_name }}</td>

                <td>{{ row.tenure_months }}</td>

                <td>
                    {{ "%.2f"|format(
                        row.predicted_churn_probability * 100
                    ) }}%
                </td>

                <td>
                    ₹{{ "%.2f"|format(
                        row.expected_revenue_at_risk
                    ) }}
                </td>

                <td>
                    <span class="risk {{ row.risk_category }}">
                        {{ row.risk_category }}
                    </span>
                </td>

            </tr>

            {% endfor %}

        </table>

        {% if not records %}
            <p class="empty">No matching subscribers found.</p>
        {% endif %}

    </div>
    """

    return render_page(
        "Subscribers",
        content,
        records=records,
        search=search
    )


# --------------------------------------------------
# SUPPORT COPILOT
# --------------------------------------------------

@app.route("/copilot", methods=["GET", "POST"])
def copilot_page():

    answer = None
    sources = []
    supported = None
    question = ""

    if request.method == "POST":

        question = request.form.get(
            "question", ""
        ).strip()

        if question:

            result = rag.answer_question(question)

            answer = result["answer"]
            sources = result["sources"]
            supported = result["supported"]

    content = """
    <div class="section">

        <h2>Ask Tata Play Policy Assistant</h2>

        <p class="muted">
            Ask questions about recharge, refunds, plans,
            technical support and cancellation policies.
        </p>

        <form method="POST">

            <textarea
                name="question"
                rows="4"
                placeholder="Example: What happens if my recharge fails?"
                required
            >{{ question }}</textarea>

            <button type="submit">Ask Copilot</button>

        </form>

        {% if answer %}

            <div class="answer">

                <h3>Copilot Response</h3>

                <p>{{ answer }}</p>

                <br>

                <strong>Supported:</strong>

                {{ "Yes" if supported else "No" }}

                <br><br>

                <strong>Policy Sources:</strong>

                {% if sources %}

                    <ul>
                    {% for source in sources %}
                        <li>{{ source }}</li>
                    {% endfor %}
                    </ul>

                {% else %}

                    <p>No supporting policy document found.</p>

                {% endif %}

            </div>

        {% endif %}

    </div>
    """

    return render_page(
        "Support Copilot",
        content,
        answer=answer,
        sources=sources,
        supported=supported,
        question=question
    )


# --------------------------------------------------
# TICKET MANAGEMENT
# --------------------------------------------------

@app.route("/tickets")
def tickets_page():

    tickets = load_tickets()

    records = (
        tickets.head(100).to_dict("records")
        if not tickets.empty else []
    )

    content = """
    <div class="section">

        <h2>Processed Support Tickets</h2>

        <p class="muted">
            Ticket classification and structured extraction results.
        </p>

        <br>

        <table>

            <tr>
                <th>Ticket ID</th>
                <th>Subscriber</th>
                <th>Predicted Category</th>
                <th>Extracted Category</th>
                <th>Urgency</th>
                <th>Refund Requested</th>
                <th>Valid</th>
            </tr>

            {% for row in records %}

            <tr>

                <td>{{ row.ticket_id }}</td>

                <td>{{ row.subscriber_id }}</td>

                <td>{{ row.predicted_category }}</td>

                <td>{{ row.extracted_category }}</td>

                <td>{{ row.urgency }}</td>

                <td>{{ row.wants_refund }}</td>

                <td>{{ row.extraction_valid }}</td>

            </tr>

            {% endfor %}

        </table>

        {% if not records %}
            <p class="empty">No ticket records available.</p>
        {% endif %}

    </div>
    """

    return render_page(
        "Ticket Management",
        content,
        records=records
    )


# --------------------------------------------------
# RETENTION RECOMMENDATIONS
# --------------------------------------------------

@app.route("/retention")
def retention_page():

    retention = load_retention()

    search = request.args.get(
        "search", ""
    ).strip()

    risk_filter = request.args.get(
        "risk", ""
    ).strip()

    if not retention.empty:

        if search:

            retention = retention[
                retention["subscriber_id"]
                .astype(str)
                .str.contains(search, case=False, na=False)
            ]

        if risk_filter in ["High", "Medium", "Low"]:

            retention = retention[
                retention["risk_band"] == risk_filter
            ]

        retention = retention.head(100)

    records = (
        retention.to_dict("records")
        if not retention.empty else []
    )

    content = """
    <div class="section">

        <h2>Retention Recommendation Search</h2>

        <form method="GET">

            <input
                type="text"
                name="search"
                placeholder="Search Subscriber ID"
                value="{{ search }}"
            >

            <select name="risk">

                <option value="">All Risk Categories</option>

                <option value="High">High Risk</option>

                <option value="Medium">Medium Risk</option>

                <option value="Low">Low Risk</option>

            </select>

            <button type="submit">Search</button>

        </form>

    </div>


    <div class="section">

        <h2>Retention Recommendations</h2>

        <table>

            <tr>
                <th>Subscriber ID</th>
                <th>Risk Band</th>
                <th>Recommended Action</th>
                <th>Policy Source</th>
            </tr>

            {% for row in records %}

            <tr>

                <td>{{ row.subscriber_id }}</td>

                <td>
                    <span class="risk {{ row.risk_band }}">
                        {{ row.risk_band }}
                    </span>
                </td>

                <td>{{ row.recommended_action }}</td>

                <td>{{ row.policy_source }}</td>

            </tr>

            {% endfor %}

        </table>

        {% if not records %}
            <p class="empty">No recommendations found.</p>
        {% endif %}

    </div>
    """

    return render_page(
        "Retention",
        content,
        records=records,
        search=search
    )


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    print("\nTATA PLAY RETENTION & SUPPORT COPILOT")

    print("Dashboard: http://127.0.0.1:5000")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
