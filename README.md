# Customer Churn Prediction

An end-to-end machine learning application that predicts whether a telecommunications customer is likely to discontinue their service. The project uses the Telco Customer Churn dataset and combines data preprocessing, exploratory data analysis, machine learning model comparison, threshold optimization, and independent model evaluation.

The selected Gradient Boosting model is integrated with a Flask REST API and an interactive web dashboard. The application also includes Docker containerization, automated API testing, and GitHub Actions continuous integration.

## Live Demo

- **Live Dashboard:** https://customer-churn-prediction-my-websit.vercel.app/
- **Live API:** https://customer-churn-prediction-lac.vercel.app/
- **API Health Check:** https://customer-churn-prediction-lac.vercel.app/health
- **GitHub Repository:** https://github.com/yuvasri2807/customer-churn-prediction

## Features

- Exploratory Data Analysis (EDA)
- Dataset quality checks and preprocessing
- Numerical and categorical feature preparation
- Training and comparison of multiple machine learning models
- Dummy Classifier baseline
- Logistic Regression, Random Forest, and Gradient Boosting
- Model evaluation using accuracy, precision, recall, and F1-score
- Classification threshold optimization
- Independent test-set evaluation
- Model-based feature importance
- Permutation feature importance
- Confusion matrix visualization
- Model persistence using Joblib
- Flask REST API for customer churn predictions
- Interactive web dashboard
- Customer input validation and error handling
- Docker containerization
- Docker Compose application management
- Automated API testing using Pytest
- GitHub Actions continuous integration
- Cloud deployment using Vercel

## Project Structure

```text
customer-churn-ml/
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── api/
│   └── index.py
│
├── app/
│   ├── __init__.py
│   └── app.py
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── model/
│   ├── churn_model.pkl
│   ├── model_metadata.json
│   ├── model_comparison.csv
│   ├── threshold_comparison.csv
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── permutation_importance.png
│
├── my-website/
│   └── index.html
│
├── src/
│   ├── data_check.py
│   ├── eda.py
│   ├── preprocess.py
│   └── train.py
│
├── tests/
│   └── test_api.py
│
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── pytest.ini
├── vercel.json
└── README.md
```

## Dataset

The project uses the Telco Customer Churn dataset, which contains telecommunications customer information and their service subscription details.

### Dataset Characteristics

| Description | Value |
|---|---:|
| Total records | 7,043 |
| Original columns | 21 |
| Categorical columns | 15 |
| Numerical columns | 4 |
| Features used | 19 |
| Target variable | Churn |

The dataset contains customer demographics, account information, subscribed services, contract types, payment methods, monthly charges, total charges, and customer tenure.

The target variable indicates whether a customer has discontinued the service.

## Machine Learning Workflow

The project follows an end-to-end machine learning workflow.

1. **Data Checking:** Examines dataset structure, data types, missing values, and data quality.
2. **Exploratory Data Analysis:** Analyzes customer characteristics and churn patterns using visualizations.
3. **Preprocessing:** Prepares numerical and categorical features for machine learning.
4. **Data Splitting:** Separates the dataset into training, validation, and testing sets.
5. **Model Training:** Trains multiple classification algorithms.
6. **Model Comparison:** Compares models using classification evaluation metrics.
7. **Threshold Optimization:** Evaluates different probability thresholds using validation data.
8. **Final Evaluation:** Evaluates the selected model on independent test data.
9. **Model Persistence:** Saves the selected model and optimized threshold using Joblib.
10. **Application Integration:** Connects the trained model to a Flask API and interactive dashboard.

## Dataset Splitting

| Dataset | Records |
|---|---:|
| Training | 4,225 |
| Validation | 1,409 |
| Testing | 1,409 |
| **Total** | **7,043** |

The validation dataset is used for threshold optimization. The independent test dataset is reserved for final model evaluation.

## Model Training and Comparison

Three machine learning classification algorithms are trained and compared:

- Logistic Regression
- Random Forest
- Gradient Boosting

A Dummy Classifier is also included as a baseline model.

The models are evaluated using accuracy, precision, recall, and F1-score.

### Model Comparison Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 75.02% | 51.85% | 82.35% | 63.64% |
| Random Forest | 78.78% | 59.12% | 64.97% | 61.91% |
| Gradient Boosting | 80.98% | 68.53% | 52.41% | 59.39% |

Gradient Boosting achieved the highest accuracy and precision in the model comparison stage. It was selected for further threshold optimization.

## Threshold Optimization

Machine learning classification models generate probabilities that must be converted into class predictions using a decision threshold.

Instead of relying only on the default threshold of 0.50, this project evaluates different thresholds to improve the balance between precision and recall.

The threshold is selected based on the highest F1-score on the validation dataset.

### Selected Model

| Parameter | Value |
|---|---|
| Model | Gradient Boosting |
| Optimized threshold | 0.35 |
| Validation precision | 58.59% |
| Validation recall | 71.12% |
| Validation F1-score | 64.25% |

**Classification rule:**

```python
churn_probability >= 0.35
```

Customers with a predicted churn probability greater than or equal to 0.35 are classified as likely to churn.

The selected model and optimized threshold are saved together in `model/churn_model.pkl` using Joblib.

## Final Model Performance

The selected Gradient Boosting model is evaluated using the independent test dataset.

### Independent Test Results

| Metric | Test Score |
|---|---:|
| Accuracy | 77.36% |
| Precision | 56.07% |
| Recall | 67.91% |
| F1-Score | 61.43% |
| ROC-AUC | 82.91% |
| PR-AUC | 62.79% |

The evaluation considers both classification performance and the model's ability to distinguish between customers who churn and those who do not.

- **Accuracy:** Measures overall prediction correctness.
- **Precision:** Measures how many predicted churn customers actually churned.
- **Recall:** Measures how many actual churn customers were identified.
- **F1-score:** Balances precision and recall.
- **ROC-AUC and PR-AUC:** Provide additional evaluation across different classification thresholds.

## Feature Importance

Feature importance analysis is performed to understand which customer attributes contribute most to the model's predictions.

Two approaches are used:

1. Model-based feature importance
2. Permutation feature importance

The important features identified through permutation importance include:

- Contract
- Tenure
- TechSupport
- InternetService
- OnlineSecurity
- MonthlyCharges
- PaymentMethod
- TotalCharges

The following visualizations are generated during model development:

- `model/feature_importance.png`
- `model/permutation_importance.png`

These analyses help interpret the model's predictive behavior. Feature importance indicates predictive contribution and does not establish causation.

## Flask REST API

The trained machine learning model is integrated into a Flask REST API.

The backend application is implemented in `app/app.py`.

The API loads the saved model and threshold using Joblib and processes customer information submitted through JSON requests.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API home |
| GET | `/health` | API health check |
| POST | `/predict` | Predicts customer churn |

### Prediction Workflow

1. Receives customer information through a POST request.
2. Validates the incoming JSON data.
3. Prepares the input for the trained model.
4. Generates the churn probability.
5. Applies the optimized classification threshold.
6. Returns the prediction and probability as a JSON response.

### Input Validation

The API includes validation for:

- Missing required fields
- Invalid JSON requests
- Negative tenure values
- Negative monthly charges
- Invalid customer input values

## Interactive Web Dashboard

The project includes an interactive web dashboard developed using HTML, CSS, and JavaScript.

The dashboard allows users to enter customer details and submit them to the Flask API.

It displays the predicted churn result and churn probability based on the trained machine learning model.

### Live Dashboard

https://customer-churn-prediction-my-websit.vercel.app/

## Docker Deployment

The application is containerized using Docker and managed using Docker Compose.

The Docker setup runs the Flask API and web dashboard as application services.

### Start the Application

```bash
docker compose up -d --build
```

### Check Running Services

```bash
docker compose ps
```

### View Application Logs

```bash
docker compose logs
```

### Stop the Application

```bash
docker compose down
```

### Local Application URLs

| Component | URL |
|---|---|
| Dashboard | http://localhost:8000 |
| API | http://localhost:5001 |
| Health Check | http://localhost:5001/health |

## Cloud Deployment

The application is deployed using Vercel.

The Flask REST API and the interactive dashboard are deployed as separate Vercel projects connected to the same GitHub repository.

### Deployment URLs

| Component | URL |
|---|---|
| Live Dashboard | https://customer-churn-prediction-my-websit.vercel.app/ |
| Live API | https://customer-churn-prediction-lac.vercel.app/ |
| API Health Check | https://customer-churn-prediction-lac.vercel.app/health |

The dashboard communicates with the deployed Flask API to submit customer information and receive churn predictions.

GitHub integration enables automatic deployment when updated code is pushed to the connected repository.

## Automated API Testing

The Flask API is tested using Pytest.

**Test file:** `tests/test_api.py`

The test suite covers:

- Home endpoint
- Valid prediction requests
- Missing required fields
- Invalid JSON requests
- Health endpoint
- Negative tenure values
- Negative monthly charges
- Invalid contract values

### Run Tests

```bash
pytest
```

### Run Tests with Details

```bash
pytest -v
```

### Run API Tests Only

```bash
pytest tests/test_api.py -v
```

**Test result:** 8 tests passed.

## Continuous Integration

GitHub Actions is used to automate API testing.

**Workflow file:** `.github/workflows/tests.yml`

The workflow runs the automated test suite when changes are pushed to the GitHub repository.

This helps verify application functionality and identify errors during development.

## Performance Decisions

- Multiple classification algorithms are compared before selecting the final model.
- A Dummy Classifier is used as a baseline.
- Validation data is used for threshold optimization.
- The independent test dataset is reserved for final evaluation.
- Gradient Boosting is selected based on the model comparison and subsequent threshold optimization.
- Permutation importance is used to understand feature contributions.

## Known Limitations

- Model performance depends on the quality and distribution of the training dataset.
- Predictions are based on historical telecommunications customer data.
- Model performance may change when applied to different customer populations.
- Feature importance does not establish causal relationships.
- The application is a demonstration project and is not a production-ready customer retention system.

## Future Improvements

- Experiment with additional machine learning algorithms.
- Improve model performance through hyperparameter tuning.
- Add model monitoring and drift detection.
- Improve dashboard visualizations and reporting.
- Explore additional cloud deployment and scalability options.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.13 |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Backend | Flask, Flask-CORS |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Docker, Docker Compose, Vercel, Gunicorn |
| Testing | Pytest |
| Version Control | Git, GitHub |
| Continuous Integration | GitHub Actions |

## License

This project is developed for educational and portfolio purposes.
