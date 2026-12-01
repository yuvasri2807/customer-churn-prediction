\# Customer Churn Prediction



An end-to-end machine learning application that predicts whether a telecommunications customer is likely to discontinue their service. The project uses the Telco Customer Churn dataset and combines data preprocessing, exploratory data analysis, machine learning model comparison, threshold optimization, and independent model evaluation.



The selected Gradient Boosting model is integrated with a Flask REST API and an interactive web dashboard. The application also includes Docker containerization, automated API testing, and GitHub Actions continuous integration.



\## Features



\- Exploratory Data Analysis (EDA)

\- Dataset quality checks and preprocessing

\- Numerical and categorical feature preparation

\- Training and comparison of multiple machine learning models

\- Dummy Classifier baseline

\- Logistic Regression, Random Forest, and Gradient Boosting

\- Model evaluation using accuracy, precision, recall, and F1-score

\- Classification threshold optimization

\- Independent test-set evaluation

\- Model-based feature importance

\- Permutation feature importance

\- Confusion matrix visualization

\- Model persistence using Joblib

\- Flask REST API for customer churn predictions

\- Interactive web dashboard

\- Customer input validation and error handling

\- Docker containerization

\- Docker Compose application management

\- Automated API testing using Pytest

\- GitHub Actions continuous integration



\## Project Structure



```text

customer-churn-ml/

├── .github/

│   └── workflows/

│       └── tests.yml

├── app/

│   └── app.py

├── data/

│   └── Telco-Customer-Churn.csv

├── model/

│   ├── churn\_model.pkl

│   ├── model\_metadata.json

│   ├── model\_comparison.csv

│   ├── threshold\_comparison.csv

│   ├── confusion\_matrix.png

│   ├── feature\_importance.png

│   └── permutation\_importance.png

├── my-website/

│   └── index.html

├── src/

│   ├── data\_check.py

│   ├── eda.py

│   ├── preprocess.py

│   └── train.py

├── tests/

│   └── test\_api.py

├── Dockerfile

├── compose.yaml

├── requirements.txt

├── pytest.ini

└── README.md

```



\## Dataset



The project uses the Telco Customer Churn dataset, which contains telecommunications customer information and their service subscription details.



Dataset characteristics:



\- Total records: 7,043

\- Original columns: 21

\- Categorical columns: 15

\- Numerical columns: 4

\- Features used: 19

\- Target variable: `Churn`



The dataset contains customer demographics, account information, subscribed services, contract types, payment methods, monthly charges, total charges, and customer tenure.



The target variable indicates whether a customer has discontinued the service.



\## Machine Learning Workflow



The project follows an end-to-end machine learning workflow.



1\. \*\*Data checking:\*\* Examines dataset structure, data types, missing values, and data quality.

2\. \*\*Exploratory Data Analysis:\*\* Analyzes customer characteristics and churn patterns using visualizations.

3\. \*\*Preprocessing:\*\* Prepares numerical and categorical features for machine learning.

4\. \*\*Data splitting:\*\* Separates the dataset into training, validation, and testing sets.

5\. \*\*Model training:\*\* Trains multiple classification algorithms.

6\. \*\*Model comparison:\*\* Compares models using classification evaluation metrics.

7\. \*\*Threshold optimization:\*\* Evaluates different probability thresholds using validation data.

8\. \*\*Final evaluation:\*\* Evaluates the selected model on independent test data.

9\. \*\*Model persistence:\*\* Saves the selected model and optimized threshold using Joblib.

10\. \*\*Application integration:\*\* Connects the trained model to a Flask API and interactive dashboard.



\### Dataset Splitting



| Dataset | Records |

|---|---:|

| Training | 4,225 |

| Validation | 1,409 |

| Testing | 1,409 |

| Total | 7,043 |



The validation dataset is used for threshold optimization. The independent test dataset is reserved for final model evaluation.



\## Model Training and Comparison



Three machine learning classification algorithms are trained and compared:



\- Logistic Regression

\- Random Forest

\- Gradient Boosting



A Dummy Classifier is also included as a baseline model.



The models are evaluated using accuracy, precision, recall, and F1-score.



\### Model Comparison Results



| Model | Accuracy | Precision | Recall | F1-Score |

|---|---:|---:|---:|---:|

| Logistic Regression | 75.02% | 51.85% | 82.35% | 63.64% |

| Random Forest | 78.78% | 59.12% | 64.97% | 61.91% |

| Gradient Boosting | 80.98% | 68.53% | 52.41% | 59.39% |



Gradient Boosting achieved the highest accuracy and precision in the model comparison stage. It was selected for further threshold optimization.



\## Threshold Optimization



Machine learning classification models generate probabilities that must be converted into class predictions using a decision threshold.



Instead of relying only on the default threshold of 0.50, this project evaluates different thresholds to improve the balance between precision and recall.



The threshold is selected based on the highest F1-score on the validation dataset.



\### Selected Model



\- Model: Gradient Boosting

\- Optimized threshold: 0.35

\- Validation precision: 58.59%

\- Validation recall: 71.12%

\- Validation F1-score: 64.25%



The classification rule is:



```python

churn\_probability >= 0.35

```



Customers with a predicted churn probability greater than or equal to 0.35 are classified as likely to churn.



The selected model and optimized threshold are saved together in `model/churn\_model.pkl` using Joblib.



\## Final Model Performance



The selected Gradient Boosting model is evaluated using the independent test dataset.



\### Independent Test Results



| Metric | Test Score |

|---|---:|

| Accuracy | 77.36% |

| Precision | 56.07% |

| Recall | 67.91% |

| F1-Score | 61.43% |

| ROC-AUC | 82.91% |

| PR-AUC | 62.79% |



The evaluation considers both classification performance and the model's ability to distinguish between customers who churn and those who do not.



Accuracy measures overall prediction correctness. Precision measures how many predicted churn customers actually churned. Recall measures how many actual churn customers were identified. F1-score balances precision and recall.



ROC-AUC and PR-AUC provide additional evaluation across different classification thresholds.



\## Feature Importance



Feature importance analysis is performed to understand which customer attributes contribute most to the model's predictions.



Two approaches are used:



\- Model-based feature importance

\- Permutation feature importance



The important features identified through permutation importance include:



\- Contract

\- Tenure

\- TechSupport

\- InternetService

\- OnlineSecurity

\- MonthlyCharges

\- PaymentMethod

\- TotalCharges



The following visualizations are generated during model development:



\- `model/feature\_importance.png`

\- `model/permutation\_importance.png`



These analyses help interpret the model's predictive behavior. Feature importance indicates predictive contribution and does not establish causation.



\## Flask REST API



The trained machine learning model is integrated into a Flask REST API.



The backend application is implemented in:



`app/app.py`



The API loads the saved model and threshold using Joblib and processes customer information submitted through JSON requests.



\### API Endpoints



| Method | Endpoint | Description |

|---|---|---|

| GET | `/` | API home |

| GET | `/health` | API health check |

| POST | `/predict` | Predicts customer churn |



\### Prediction Workflow



1\. Receives customer information through a POST request.

2\. Validates the incoming JSON data.

3\. Prepares the input for the trained model.

4\. Generates the churn probability.

5\. Applies the optimized classification threshold.

6\. Returns the prediction and probability as a JSON response.



\### Input Validation



The API includes validation for:



\- Missing required fields

\- Invalid JSON requests

\- Negative tenure values

\- Negative monthly charges

\- Invalid contract values



Error handling is included to prevent invalid requests from being processed as valid predictions.



\## Interactive Dashboard



The project includes an interactive web dashboard developed using HTML, CSS, and JavaScript.



The frontend is implemented in:



`my-website/index.html`



The dashboard allows users to enter customer information and obtain churn predictions through the Flask REST API.



\### Dashboard Functionality



\- Customer information input

\- API integration

\- Churn prediction

\- Churn probability display

\- Interactive prediction results



The dashboard communicates with the backend API and displays the prediction returned by the trained machine learning model.



\## Docker Deployment



Docker is used to containerize the application and provide a consistent environment for running the dashboard and Flask API.



\### Docker Components



\- `Dockerfile` defines the application container.

\- `compose.yaml` manages the application services.

\- Flask API handles customer prediction requests.

\- Dashboard provides the user interface.



\### Deployment Commands



Start the application and build the Docker images:



```bash

docker compose up -d --build

```



Check running containers:



```bash

docker compose ps

```



View application logs:



```bash

docker compose logs

```



Stop the application:



```bash

docker compose down

```



\### Application URLs



| Component | URL |

|---|---|

| Interactive Dashboard | http://localhost:8000 |

| Flask API | http://localhost:5001 |

| API Health Check | http://localhost:5001/health |



The dashboard and Flask API run as containerized application services managed by Docker Compose.



\## Automated API Testing



The Flask API is tested using Pytest.



The test implementation is located in:



`tests/test\_api.py`



A total of eight automated test cases are implemented.



\### Test Cases



1\. API home endpoint

2\. Valid customer prediction

3\. Missing required fields

4\. Invalid JSON request

5\. Health check endpoint

6\. Negative tenure validation

7\. Negative monthly charges validation

8\. Invalid contract validation



\### API Testing Commands



Run the complete test suite:



```bash

pytest

```



Run tests with detailed output:



```bash

pytest -v

```



Run only the API test file:



```bash

pytest tests/test\_api.py -v

```



\### Test Results



\*\*8/8 tests passed.\*\*



All implemented API tests passed successfully, covering the prediction endpoint, health check, and input validation scenarios.



\## Continuous Integration



GitHub Actions is used to automate API testing whenever changes are pushed to the repository.



The workflow is defined in:



`.github/workflows/tests.yml`



The CI workflow performs the following operations:



1\. Checks out the project repository.

2\. Sets up Python 3.13.

3\. Installs the project dependencies.

4\. Executes automated tests using Pytest.

5\. Reports the test results.



The workflow runs in a Linux environment and helps identify application issues during development.



\## Performance and Evaluation Decisions



Several machine learning and development decisions were made during this project.



\### Model comparison



Multiple classification algorithms were evaluated rather than relying on a single model. A Dummy Classifier was included as a baseline for comparison.



\### Evaluation metrics



Accuracy, precision, recall, and F1-score were considered to understand different aspects of classification performance.



\### Threshold optimization



The classification threshold was optimized using validation data to improve the precision-recall balance.



\### Independent test evaluation



The test dataset was kept separate from model selection and threshold optimization to provide an independent final evaluation.



\### Model persistence



The selected model and optimized threshold were stored together using Joblib to maintain consistent prediction behavior in the API.



\### Application reliability



Input validation, automated API tests, Docker containerization, and continuous integration were included to support reliable application execution.



\## Known Limitations



\- Model performance depends on the quality and representativeness of the dataset.

\- Historical customer behavior may not fully reflect future customer behavior.

\- The selected classification threshold may not be suitable for every business scenario.

\- Predicted probabilities cannot guarantee actual customer behavior.

\- Model performance may change as customer behavior and service conditions evolve.

\- Periodic model evaluation and retraining may be required.

\- Further evaluation using real-world customer data would be necessary before production deployment.

\- The application is intended as a machine learning portfolio and demonstration project.



\## Development Notes



The project is organized into separate components for data analysis, model development, application deployment, and testing.



The main responsibilities are:



\- `data\_check.py` examines dataset quality and structure.

\- `eda.py` performs exploratory data analysis.

\- `preprocess.py` handles data preprocessing.

\- `train.py` manages model training, comparison, threshold optimization, evaluation, and model saving.

\- `app.py` implements the Flask REST API and prediction functionality.

\- `index.html` provides the interactive frontend dashboard.

\- `test\_api.py` contains automated API tests.

\- `Dockerfile` and `compose.yaml` support containerized application execution.

\- `tests.yml` defines the GitHub Actions testing workflow.



This organization separates machine learning development from API functionality, frontend interaction, and automated testing.



\## Future Improvements



\- Additional classification algorithms and hyperparameter tuning.

\- Customer segmentation and behavioral analysis.

\- SHAP-based model explainability.

\- Additional dashboard visualizations.

\- Model monitoring and data drift detection.

\- Automated model retraining.

\- Cloud deployment.

\- Production-level logging and monitoring.

\- Evaluation using additional real-world customer data.



\## Technology Stack



\- \*\*Programming Language:\*\* Python 3.13

\- \*\*Data Processing:\*\* Pandas, NumPy

\- \*\*Data Visualization:\*\* Matplotlib

\- \*\*Machine Learning:\*\* Scikit-learn

\- \*\*Model Persistence:\*\* Joblib

\- \*\*Backend:\*\* Flask, Flask-CORS

\- \*\*Frontend:\*\* HTML, CSS, JavaScript

\- \*\*Application Server:\*\* Gunicorn

\- \*\*Containerization:\*\* Docker, Docker Compose

\- \*\*Testing:\*\* Pytest

\- \*\*Version Control:\*\* Git, GitHub

\- \*\*Continuous Integration:\*\* GitHub Actions



\## License



This project was developed as a machine learning portfolio project for educational and demonstration purposes.

