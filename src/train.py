# ============================================================
# 1. LOAD DATASET
# ============================================================

import json
import os
from datetime import datetime

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

os.makedirs("model", exist_ok=True)

df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("Dataset shape:", df.shape)


# ============================================================
# 2. CLEAN DATA
# ============================================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(0)

df = df.drop("customerID", axis=1)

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

# Baseline model
baseline_model = DummyClassifier(
    strategy="most_frequent"
)

# Machine learning models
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
# 7A. CROSS-VALIDATION WITH THRESHOLD OPTIMIZATION
# ============================================================

print("\n" + "=" * 70)
print("5-FOLD CROSS-VALIDATION")
print("=" * 70)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_results = []

thresholds = np.arange(0.20, 0.81, 0.05)

for name, classifier in models.items():

    if name == "Dummy Baseline":
        continue

    cv_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    probabilities = cross_val_predict(
        cv_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    best_cv_f1 = 0
    best_cv_threshold = 0.5

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_train,
            predictions
        )

        if score > best_cv_f1:
            best_cv_f1 = score
            best_cv_threshold = threshold

    cv_results.append({
        "Model": name,
        "Best Threshold": best_cv_threshold,
        "Cross-Validation F1": best_cv_f1
    })

    print(
        f"{name}: "
        f"Best Threshold = {best_cv_threshold:.2f}, "
        f"F1 = {best_cv_f1:.4f}"
    )

cv_results_df = pd.DataFrame(cv_results)

# ============================================================
# 8. TRAIN AND COMPARE MODELS
# ============================================================

results = []
trained_models = {}

# ------------------------------------------------------------
# Train and evaluate real machine learning models
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Train and evaluate baseline model
# ------------------------------------------------------------

print("\nTraining: Dummy Baseline")

baseline_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", baseline_model)
    ]
)

baseline_pipeline.fit(X_train, y_train)

# Baseline predictions
y_baseline_pred = baseline_pipeline.predict(X_val)

baseline_accuracy = accuracy_score(
    y_val,
    y_baseline_pred
)

baseline_precision = precision_score(
    y_val,
    y_baseline_pred,
    zero_division=0
)

baseline_recall = recall_score(
    y_val,
    y_baseline_pred,
    zero_division=0
)

baseline_f1 = f1_score(
    y_val,
    y_baseline_pred,
    zero_division=0
)

results.append({
    "Model": "Dummy Baseline",
    "Accuracy": baseline_accuracy,
    "Precision": baseline_precision,
    "Recall": baseline_recall,
    "F1 Score": baseline_f1,
    "ROC-AUC": None,
    "PR-AUC": None
})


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
# 10. THRESHOLD OPTIMIZATION FOR ALL MODELS
# ============================================================

thresholds = [
    0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80
]

all_threshold_results = []

for name, model in trained_models.items():

    print("\nOptimizing threshold for:", name)

    y_val_probability = model.predict_proba(X_val)[:, 1]

    for threshold in thresholds:

        y_val_pred = (
            y_val_probability >= threshold
        ).astype(int)

        all_threshold_results.append({
            "Model": name,
            "Threshold": threshold,
            "Precision": precision_score(
                y_val, y_val_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_val, y_val_pred, zero_division=0
            ),
            "F1 Score": f1_score(
                y_val, y_val_pred, zero_division=0
            )
        })


# ============================================================
# 11. COMPARE ALL MODEL-THRESHOLD COMBINATIONS
# ============================================================

all_threshold_df = pd.DataFrame(all_threshold_results)

print("\n" + "=" * 70)
print("MODEL AND THRESHOLD COMPARISON")
print("=" * 70)

print(
    all_threshold_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 12. SELECT BEST MODEL AND THRESHOLD
# ============================================================

best_result = all_threshold_df.loc[
    all_threshold_df["F1 Score"].idxmax()
]

best_model_name = best_result["Model"]

best_model = trained_models[best_model_name]

best_threshold = best_result["Threshold"]

# Keep only the selected model's threshold results
threshold_df = all_threshold_df[
    all_threshold_df["Model"] == best_model_name
].copy()

print("\nSelected model:", best_model_name)
print("Selected threshold:", best_threshold)
print("Validation precision:", best_result["Precision"])
print("Validation recall:", best_result["Recall"])
print("Validation F1 score:", best_result["F1 Score"])


# ============================================================
# 13. FINAL TEST EVALUATION
# ============================================================

# Predict churn probabilities using the selected model
y_test_probability = best_model.predict_proba(X_test)[:, 1]

# Apply the selected threshold
y_test_pred = (
    y_test_probability >= best_threshold
).astype(int)

# Calculate test metrics
test_accuracy = accuracy_score(y_test, y_test_pred)

test_precision = precision_score(
    y_test, y_test_pred, zero_division=0
)

test_recall = recall_score(
    y_test, y_test_pred, zero_division=0
)

test_f1 = f1_score(
    y_test, y_test_pred, zero_division=0
)

test_roc_auc = roc_auc_score(
    y_test, y_test_probability
)

test_pr_auc = average_precision_score(
    y_test, y_test_probability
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
cm = confusion_matrix(y_test, y_test_pred)
print(cm)

# Plot and save confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)
disp.plot(cmap="Blues", values_format="d")
plt.title("Customer Churn Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.savefig(
    "model/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

print("Confusion matrix image saved: model/confusion_matrix.png")

# ============================================================
# 15. SAVE MODEL
# ============================================================

model_data = {
    "model": best_model,
    "threshold": float(best_threshold)
}

joblib.dump(model_data, "model/churn_model.pkl")

# ============================================================
# 16. FEATURE IMPORTANCE
# ============================================================

feature_importance = best_model.named_steps["classifier"].feature_importances_

feature_names = best_model.named_steps["preprocessor"].get_feature_names_out()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": feature_importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features:")
print(importance_df.head(15))

# ============================================================
# 17. FEATURE IMPORTANCE VISUALIZATION
# ============================================================

top_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Top 15 Features Influencing Customer Churn")

plt.tight_layout()

plt.savefig("model/feature_importance.png")

plt.show()

print("Feature importance chart saved!")


# ============================================================
# 18. PERMUTATION FEATURE IMPORTANCE
# ============================================================

perm_result = permutation_importance(
    best_model,
    X_val,
    y_val,
    n_repeats=10,
    random_state=42,
    scoring="roc_auc",
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "Feature": X_val.columns,
    "Importance": perm_result.importances_mean
})

permutation_df = permutation_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Permutation Important Features:")
print(permutation_df.head(15).to_string(index=False))

# ============================================================
# 19. PERMUTATION IMPORTANCE VISUALIZATION
# ============================================================

top_permutation = permutation_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_permutation["Feature"],
    top_permutation["Importance"]
)

plt.xlabel("Decrease in ROC-AUC")
plt.ylabel("Features")
plt.title("Permutation Feature Importance")

plt.tight_layout()

plt.savefig("model/permutation_importance.png")

plt.show()

print("Permutation importance chart saved!")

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

with open("model/model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)


# ============================================================
# 17. SAVE MODEL COMPARISON
# ============================================================

results_df.to_csv("model/model_comparison.csv", index=False)


# ============================================================
# 18. SAVE THRESHOLD COMPARISON
# ============================================================

threshold_df.to_csv("model/threshold_comparison.csv", index=False)

print("\n" + "=" * 70)
print("MODEL ARTIFACTS SAVED SUCCESSFULLY")
print("=" * 70)

print("Model: model/churn_model.pkl")
print("Metadata: model/model_metadata.json")
print("Model comparison: model/model_comparison.csv")
print("Threshold comparison: model/threshold_comparison.csv")
print("Confusion matrix: model/confusion_matrix.png")
