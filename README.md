\# Customer Churn Prediction



\## Project Overview



Customer Churn Prediction is a machine learning project that predicts whether a customer is likely to leave a telecom service.



The project uses customer information, machine learning algorithms, a Flask REST API, Docker, and a web dashboard to generate churn predictions.



\## Objectives



\- Analyze customer data and identify churn patterns.

\- Build and compare multiple machine learning models.

\- Optimize the classification decision threshold.

\- Develop a Flask API for customer predictions.

\- Deploy the application using Docker.

\- Provide an interactive web dashboard.



\## Technologies Used



\- \*\*Programming:\*\* Python

\- \*\*Data Analysis:\*\* Pandas, NumPy

\- \*\*Data Visualization:\*\* Matplotlib

\- \*\*Machine Learning:\*\* Scikit-learn

\- \*\*Model Saving:\*\* Joblib

\- \*\*Backend:\*\* Flask

\- \*\*Frontend:\*\* HTML, CSS, JavaScript

\- \*\*Containerization:\*\* Docker, Docker Compose

\- \*\*Testing:\*\* Pytest

\- \*\*Version Control:\*\* Git and GitHub



\## Dataset



The project uses the Telco Customer Churn dataset.



\- Total records: 7,043

\- Original columns: 21

\- Features used: 19

\- Target variable: Churn



The dataset contains customer information such as tenure, contract type, monthly charges, internet services, and payment methods.



\## Machine Learning Models



Three machine learning algorithms were trained and compared:



1\. Logistic Regression

2\. Random Forest

3\. Gradient Boosting



\### Model Comparison



| Model | Accuracy | Recall | F1 Score |

|---|---:|---:|---:|

| Logistic Regression | 75.02% | 82.35% | 63.64% |

| Random Forest | 78.78% | 64.97% | 61.91% |

| Gradient Boosting | 80.98% | 52.41% | 59.39% |



Logistic Regression was selected based on its higher validation recall.



\## Final Model Performance



The final model was evaluated on the test dataset using a decision threshold of 0.65.



| Metric | Score |

|---|---:|

| Accuracy | 77.15% |

| Precision | 55.88% |

| Recall | 66.04% |

| F1 Score | 60.54% |

| ROC-AUC | 83.21% |

| PR-AUC | 62.34% |



\## Application Features



\- Customer churn prediction

\- Churn probability calculation

\- Optimized decision threshold

\- Flask REST API

\- API health-check endpoint

\- Interactive web dashboard

\- Docker-based deployment

\- Input validation and error handling



\## Project Structure



```text

customer-churn-ml/

│

├── app/

│   └── app.py

│

├── data/

│   └── Telco-Customer-Churn.csv

│

├── model/

│   ├── churn\_model.pkl

│   ├── model\_metadata.json

│   ├── model\_comparison.csv

│   ├── threshold\_comparison.csv

│   └── confusion\_matrix.png

│

├── my-website/

│   └── index.html

│

├── src/

│   ├── data\_check.py

│   ├── eda.py

│   ├── preprocess.py

│   └── train.py

│

├── tests/

│   └── test\_api.py

│

├── Dockerfile

├── compose.yaml

└── README.md

```



\## How to Run the Project



\### 1. Clone the repository



```bash

git clone https://github.com/yuvasri2807/customer-churn-prediction.git

```



\### 2. Navigate to the project folder



```bash

cd customer-churn-prediction

```



\### 3. Build and start the application



```bash

docker compose up -d --build

```



\### 4. Access the application



\- Dashboard: http://localhost:8000

\- API health check: http://localhost:5001/health



\### 5. Stop the application



```bash

docker compose down

```



\## Model Output



The application returns:



\- Churn prediction

\- Churn probability

\- Decision threshold



A customer is classified as likely to churn when the predicted churn probability is greater than or equal to 0.65.



\## Testing



The API was tested using Pytest.



Five API tests passed during project testing.



\## Future Improvements



\- Experiment with additional machine learning algorithms.

\- Improve model precision and recall.

\- Add customer segmentation.

\- Implement model monitoring.

\- Improve dashboard visualizations.



\## Author



\*\*Yuvasri\*\*



M.Tech Integrated CSE with Data Science



Vellore Institute of Technology



GitHub: https://github.com/yuvasri2807/customer-churn-prediction



