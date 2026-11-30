
from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("model/churn_model.pkl")


@app.route("/")
def home():
    return "Customer Churn Prediction API is running!"


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # Convert customer data into a DataFrame
    customer = pd.DataFrame([data])

    # Make prediction
    prediction = model.predict(customer)[0]

    if prediction == 1:
        result = "Churn"
    else:
        result = "No Churn"

    return jsonify({
        "prediction": result
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
