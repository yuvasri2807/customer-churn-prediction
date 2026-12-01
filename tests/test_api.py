import json

from app.app import app


def test_home():
    client = app.test_client()

    response = client.get("/")

    assert response.status_code == 200


def test_predict_valid_data():
    client = app.test_client()

    customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 1026.0
    }

    response = client.post(
        "/predict",
        data=json.dumps(customer),
        content_type="application/json"
    )

    assert response.status_code == 200

    result = response.get_json()

    assert "prediction" in result
    assert "churn_probability" in result
    assert "threshold" in result


def test_predict_missing_fields():
    client = app.test_client()

    customer = {
        "gender": "Female",
        "tenure": 12
    }

    response = client.post(
        "/predict",
        data=json.dumps(customer),
        content_type="application/json"
    )

    assert response.status_code == 400

    result = response.get_json()

    assert "error" in result
    assert "missing_fields" in result


def test_predict_invalid_json():
    client = app.test_client()

    response = client.post(
        "/predict",
        data="hello",
        content_type="application/json"
    )

    assert response.status_code == 400

    result = response.get_json()

    assert "error" in result

def test_health():
    client = app.test_client()

    response = client.get("/health")

    assert response.status_code == 200

    result = response.get_json()

    assert result["status"] == "healthy"