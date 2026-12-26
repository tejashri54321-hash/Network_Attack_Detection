import os
import io
import joblib
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import base64

from flask import Flask, request, render_template_string, send_file

app = Flask(__name__)

# Load the trained model and selected features
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "random_forest_selected_model.pkl"
)
FEATURE_PATH = os.path.join(
    BASE_DIR, "feature_selection", "selected_features.csv"
)

model = joblib.load(MODEL_PATH)
explainer=shap.TreeExplainer(model)
selected = pd.read_csv(FEATURE_PATH)
features = selected["Selected Features"].tolist()

# Store the latest report for this local demonstration
report_csv = None
def generate_shap_explanation(record, predicted_class):

    shap_result = explainer(record)

    class_index = int(predicted_class)

    explanation = shap.Explanation(

        values=shap_result.values[0, :, class_index],
        base_values=shap_result.base_values[0, class_index],
        data=record.iloc[0].values,
        feature_names=record.columns.tolist()
    )

    shap.plots.waterfall(explanation, show=False)

    buffer = io.BytesIO()

    plt.tight_layout()
    plt.savefig(
        buffer,
        format="png",
        bbox_inches="tight",
        dpi=150
    )

    plt.close()

    buffer.seek(0)

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Network Attack Detection</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>
        * { box-sizing: border-box; }

        body {
            margin: 0;
            font-family: Arial, sans-serif;
            background: #0b1220;
            color: #f1f5f9;
        }

        header {
            background: #111c30;
            padding: 25px 15px;
            text-align: center;
            border-bottom: 1px solid #334155;
        }

        h1 { color: #38bdf8; margin: 0 0 8px; }
        h2, h3 { margin-top: 0; }
        .subtitle, .muted { color: #aabbd0; }

        .container {
            max-width: 1100px;
            margin: 30px auto;
            padding: 0 16px;
        }

        .panel, .card {
            background: #17243a;
            border: 1px solid #2c405c;
            border-radius: 14px;
            padding: 24px;
            margin-bottom: 20px;
        }

        .upload { text-align: center; }

        input[type=file] {
            display: block;
            margin: 20px auto;
            padding: 12px;
            background: #263750;
            color: white;
            border-radius: 8px;
            max-width: 100%;
        }

        button, .download {
            display: inline-block;
            background: #0284c7;
            color: white;
            border: none;
            padding: 13px 24px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
            text-decoration: none;
        }

        button:hover, .download:hover {
            background: #0369a1;
        }

        .cards {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 15px;
        }

        .card { text-align: center; }

        .number {
            font-size: 32px;
            font-weight: bold;
            margin-top: 10px;
        }

        .total { color: #38bdf8; }
        .benign { color: #4ade80; }
        .attack { color: #fb7185; }
        .percentage { color: #fbbf24; }

        .chart-area {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 35px;
            flex-wrap: wrap;
        }

        .donut {
            width: 180px;
            height: 180px;
            border-radius: 50%;
            background: conic-gradient(
                #fb7185 0% {{ percentage }}%,
                #4ade80 {{ percentage }}% 100%
            );
            display: grid;
            place-items: center;
        }

        .donut-center {
            width: 120px;
            height: 120px;
            border-radius: 50%;
            background: #17243a;
            display: grid;
            place-items: center;
            font-size: 22px;
            font-weight: bold;
        }

        .error { color: #fda4af; }
        .notice { color: #fbbf24; }

        footer {
            text-align: center;
            color: #91a4bd;
            padding: 25px;
        }
    </style>
</head>

<body>
<header>
    <h1>NETWORK ATTACK DETECTION</h1>
    <div class="subtitle">
        Machine Learning Based Network Intrusion Detection System
    </div>
</header>

<main class="container">
    <section class="panel upload">
        <h2>Analyze Network Traffic</h2>
        <p class="muted">
            Upload a cleaned CSV containing the 15 selected features.
        </p>

        <form method="POST" enctype="multipart/form-data">
            <input type="file" name="file" accept=".csv" required>
            <button type="submit">Analyze Traffic</button>
        </form>

        {% if error %}
            <p class="error">{{ error }}</p>
        {% endif %}
    </section>

    {% if results %}
        <h2>Detection Dashboard</h2>

        <div class="cards">
            <div class="card">
                Analyzed Records
                <div class="number total">{{ total }}</div>
            </div>
            <div class="card">
                Benign Traffic
                <div class="number benign">{{ benign }}</div>
            </div>
            <div class="card">
                Attack Traffic
                <div class="number attack">{{ attacks }}</div>
            </div>
            <div class="card">
                Attack Percentage
                <div class="number percentage">{{ percentage }}%</div>
            </div>
        </div>

        <section class="panel">
            <h3>Traffic Distribution</h3>

            <div class="chart-area">
                <div class="donut">
                    <div class="donut-center">{{ percentage }}%</div>
                </div>

                <div>
                    <p class="benign">● Benign: {{ benign }}</p>
                    <p class="attack">● Attack: {{ attacks }}</p>
                    <p class="muted">Center value = attack percentage</p>
                </div>
            </div>

            {% if skipped > 0 %}
                <p class="notice">
                    Skipped {{ skipped }} rows with invalid feature values.
                </p>
            {% endif %}
        </section>

        <section class="panel">
            <h3>SHAP Explainability</h3>

            <p class="muted">
                Explanation for the first analyzed network traffic record.
            </p>

            <p>
                Predicted Result: <strong>{{ shap_label }}</strong>
            </p>

            {% if shap_image %}
                <img
                    src="data:image/png;base64,{{ shap_image }}"
                    alt="SHAP Waterfall Explanation"
                    style="width:100%; max-width:850px; background:white;
                           border-radius:10px; padding:10px;"
                >
            {% endif %}
        </section>

        <section class="panel">
            <h3>Detection Report</h3>
            <p class="muted">
                Download the uploaded records with their predicted labels.
            </p>
            <a class="download" href="/download">Download CSV Report</a>
        </section>
    {% endif %} 
</main>

<footer>
    Network Attack Detection | Random Forest Classifier
    | 15 Selected Features
</footer>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    global report_csv

    results = False
    error = None
    total = benign = attacks = skipped = 0
    percentage = 0
    shap_image = None
    shap_label = None

    if request.method == "POST":
        report_csv = None
        uploaded_file = request.files.get("file")

        if not uploaded_file or not uploaded_file.filename:
            error = "Please select a CSV file."

        elif not uploaded_file.filename.lower().endswith(".csv"):
            error = "Please upload a CSV file only."

        else:
            try:
                data = pd.read_csv(uploaded_file)

                missing = [
                    f for f in features if f not in data.columns
                ]

                if missing:
                    error = "Missing required features: " + ", ".join(missing)

                else:
                    X = data[features].apply(
                        pd.to_numeric, errors="coerce"
                    )

                    X = X.replace(
                        [float("inf"), float("-inf")], float("nan")
                    )

                    # Identify rows with valid feature values
                    valid_rows = X.notna().all(axis=1)
                    X_valid = X.loc[valid_rows]
                    skipped = int((~valid_rows).sum())

                    if X_valid.empty:
                        error = "No valid records found in the CSV."

                    else:
                        predictions = model.predict(X_valid)
                        # Generate SHAP explanation for an ATTACK record
                        attack_indices = [
                            i for i, p in enumerate(predictions) if p == 1
                        ]

                        record_index = attack_indices[0] if attack_indices else 0

                        first_record = X_valid.iloc[[record_index]]
                        first_prediction = predictions[record_index]

                        shap_image = generate_shap_explanation(
                            first_record,
                            first_prediction
                        )

                        shap_label = "ATTACK" if first_prediction == 1 else "BENIGN"

                        total = len(predictions)
                        benign = int((predictions == 0).sum())
                        attacks = int((predictions == 1).sum())

                        percentage = round(
                            (attacks / total) * 100, 2
                        )

                        # Create a report, including skipped rows
                        report = data.copy()
                        report["Predicted_Result"] = "INVALID"
                        report.loc[valid_rows, "Predicted_Result"] = [
                            "BENIGN" if p == 0 else "ATTACK"
                            for p in predictions
                        ]

                        report_csv = report.to_csv(index=False)
                        results = True

            except Exception as e:
                error = "Could not analyze the file: " + str(e)

    return render_template_string(
        HTML,
        results=results,
        error=error,
        total=total,
        benign=benign,
        attacks=attacks,
        percentage=percentage,
        skipped=skipped,
        shap_image=shap_image,
        shap_label=shap_label
    )


@app.route("/download")
def download():
    if report_csv is None:
        return "Please analyze a CSV file first.", 400

    return send_file(
        io.BytesIO(report_csv.encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True, 
        download_name="detection_report.csv"
    )


if __name__ == "__main__":
    app.run(debug=True)