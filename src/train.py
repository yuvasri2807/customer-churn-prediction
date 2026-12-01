import json
from datetime import datetime

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("Dataset shape:", df.shape)


# ============================================================
# 2. CLEAN DATA
# ============================================================

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Replace missing TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Remove customer ID because it is not useful for prediction
df = df.drop("customerID", axis=1)

# Convert target into numbers
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})


# ============================================================
# 3. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop("Churn", axis=1)
y = df["Churn"]


# ============================================================
# 4. IDENTIFY COLUMN TYPES
# ============================================================

categorical_columns = X.select_dtypes(
    include=["object", "str"]
).columns

numerical_columns = X.select_dtypes(
    exclude=["object", "str"]
).columns


print("\nCategorical columns:", len(categorical_columns))
print("Numerical columns:", len(numerical_columns))


# ============================================================
# 5. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

# 60% training, 20% validation, 20% testing

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)


print("\nTraining data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)


# ============================================================
# 6. PREPROCESSING
# ============================================================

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


# ============================================================
# 7. DEFINE MODELS
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )
}


# ============================================================
# 8. TRAIN AND COMPARE MODELS
# ============================================================

results = []
trained_models = {}

for name, classifier in models.items():

    print("\nTraining:", name)

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    model.fit(X_train, y_train)

    # Validation probabilities
    y_val_probability = model.predict_proba(X_val)[:, 1]

    # Default threshold = 0.5
    y_val_pred = (
        y_val_probability >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y_val,
        y_val_pred
    )

    precision = precision_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_val,
        y_val_probability
    )

    pr_auc = average_precision_score(
        y_val,
        y_val_probability
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    })

    trained_models[name] = model


# ============================================================
# 9. MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("VALIDATION MODEL COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 10. SELECT BEST MODEL
# ============================================================

# For churn prediction, recall is important because
# missing a customer who is likely to churn can be costly.

best_model_name = results_df.loc[
    results_df["Recall"].idxmax(),
    "Model"
]

best_model = trained_models[best_model_name]

print("\nSelected model:", best_model_name)


# ============================================================
# 11. THRESHOLD OPTIMIZATION
# ============================================================

y_val_probability = best_model.predict_proba(X_val)[:, 1]

# Test a wider range of thresholds
thresholds = [
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80
]

threshold_results = []

for threshold in thresholds:

    y_val_pred = (
        y_val_probability >= threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_val,
            y_val_pred,
            zero_division=0
        ),
        "Recall": recall_score(
            y_val,
            y_val_pred,
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_val,
            y_val_pred,
            zero_division=0
        )
    })


threshold_df = pd.DataFrame(
    threshold_results
)


print("\n" + "=" * 70)
print("THRESHOLD COMPARISON")
print("=" * 70)

print(
    threshold_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 12. SELECT BEST THRESHOLD
# ============================================================

best_threshold = threshold_df.loc[
    threshold_df["F1 Score"].idxmax(),
    "Threshold"
]

print("\nSelected threshold:", best_threshold)


# ============================================================
# 13. FINAL TEST EVALUATION
# ============================================================

y_test_probability = (
    best_model.predict_proba(X_test)[:, 1]
)

y_test_pred = (
    y_test_probability >= best_threshold
).astype(int)


test_accuracy = accuracy_score(
    y_test,
    y_test_pred
)

test_precision = precision_score(
    y_test,
    y_test_pred,
    zero_division=0
)

test_recall = recall_score(
    y_test,
    y_test_pred,
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    y_test_pred,
    zero_division=0
)

test_roc_auc = roc_auc_score(
    y_test,
    y_test_probability
)

test_pr_auc = average_precision_score(
    y_test,
    y_test_probability
)


# ============================================================
# 14. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(f"Accuracy:  {test_accuracy:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall:    {test_recall:.4f}")
print(f"F1 Score:  {test_f1:.4f}")
print(f"ROC-AUC:   {test_roc_auc:.4f}")
print(f"PR-AUC:    {test_pr_auc:.4f}")


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_test_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0
    )
)


print("Confusion Matrix:")

cm = confusion_matrix(
    y_test,
    y_test_pred
)

print(cm)


# ============================================================
# 15. SAVE MODEL
# ============================================================

model_data = {
    "model": best_model,
    "threshold": float(best_threshold)
}

joblib.dump(
    model_data,
    "model/churn_model.pkl"
)


# ============================================================
# 16. SAVE MODEL METADATA
# ============================================================

metadata = {

    "model_name": best_model_name,

    "threshold": float(best_threshold),

    "test_metrics": {
        "accuracy": float(test_accuracy),
        "precision": float(test_precision),
        "recall": float(test_recall),
        "f1_score": float(test_f1),
        "roc_auc": float(test_roc_auc),
        "pr_auc": float(test_pr_auc)
    },

    "training_data": {
        "training_rows": int(X_train.shape[0]),
        "validation_rows": int(X_val.shape[0]),
        "testing_rows": int(X_test.shape[0]),
        "features": int(X.shape[1])
    },

    "created_at": datetime.now().isoformat(),

    "random_state": 42
}


with open(
    "model/model_metadata.json",
    "w"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ============================================================
# 17. SAVE MODEL COMPARISON
# ============================================================

results_df.to_csv(
    "model/model_comparison.csv",
    index=False
)


# ============================================================
# 18. SAVE THRESHOLD COMPARISON
# ============================================================

threshold_df.to_csv(
    "model/threshold_comparison.csv",
    index=False
)


print("\n" + "=" * 70)
print("MODEL ARTIFACTS SAVED SUCCESSFULLY")
print("=" * 70)

print("Model: model/churn_model.pkl")
print("Metadata: model/model_metadata.json")
print("Model comparison: model/model_comparison.csv")
print("Threshold comparison: model/threshold_comparison.csv")
