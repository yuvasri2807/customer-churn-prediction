import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")


# Clean TotalCharges
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(0)


# Remove customerID
df = df.drop("customerID", axis=1)


# Convert Churn to numbers
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})


# Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]


# Identify categorical and numerical columns
categorical_columns = X.select_dtypes(include=["str"]).columns
numerical_columns = X.select_dtypes(exclude=["str"]).columns


print("Categorical columns:")
print(categorical_columns)

print("\nNumerical columns:")
print(numerical_columns)


# Create preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_columns
        )
    ]
)

# Create machine learning pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000))
    ]
)


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# Train model
model.fit(X_train, y_train)

print("\nModel training completed!")
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Make predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
import joblib

# Save trained model
joblib.dump(model, "model/churn_model.pkl")

print("\nModel saved successfully!")