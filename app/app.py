
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import math
from pathlib import Path


app = Flask(__name__)
CORS(app)


# Load trained ML model
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "model" / "churn_model.pkl"

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
threshold = saved_data["threshold"]


# Required customer features
required_columns = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]


# Allowed categorical values
allowed_values = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
}


@app.route("/")
def home():
    return "Customer Churn Prediction API is running!"


@app.route("/health")
def health():
    return jsonify({
        "status": "healthy"
    })


@app.route("/predict", methods=["POST"])
def predict():

    # Read JSON input
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Please provide valid customer JSON data"
        }), 400

    # Check missing fields
    missing_columns = [
        column
        for column in required_columns
        if column not in data
    ]

    if missing_columns:
        return jsonify({
            "error": "Missing customer information",
            "missing_fields": missing_columns
        }), 400

    # Validate categorical fields
    for column, allowed in allowed_values.items():

        if data[column] not in allowed:
            return jsonify({
                "error": f"Invalid value for {column}",
                "allowed_values": allowed
            }), 400

    # Validate SeniorCitizen
    senior_citizen = data["SeniorCitizen"]

    if (
        isinstance(senior_citizen, bool)
        or not isinstance(senior_citizen, int)
        or senior_citizen not in [0, 1]
    ):
        return jsonify({
            "error": "SeniorCitizen must be 0 or 1"
        }), 400

    # Validate numeric fields
    numeric_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for column in numeric_columns:

        value = data[column]

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            return jsonify({
                "error": f"{column} must be a valid number"
            }), 400

        if value < 0:
            return jsonify({
                "error": f"{column} cannot be negative"
            }), 400

    # Validate tenure range
    if data["tenure"] > 72 or not isinstance(data["tenure"], int):
        return jsonify({
            "error": "Tenure must be a whole number between 0 and 72"
        }), 400

    # Prepare customer data
    customer = pd.DataFrame([
        {
            column: data[column]
            for column in required_columns
        }
    ])

    # Predict churn probability
    probability = model.predict_proba(customer)[0][1]

    # Apply decision threshold
    if probability >= threshold:
        result = "Churn"
    else:
        result = "No Churn"

    return jsonify({
        "prediction": result,
        "churn_probability": round(float(probability), 4),
        "threshold": float(threshold)
    })


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000
    )
