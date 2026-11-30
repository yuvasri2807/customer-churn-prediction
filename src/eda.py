import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# -----------------------------
# 1. Churn Distribution
# -----------------------------

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.show()


# -----------------------------
# 2. Contract vs Churn
# -----------------------------

print("\nContract vs Churn:")
print(pd.crosstab(df["Contract"], df["Churn"]))

sns.countplot(data=df, x="Contract", hue="Churn")

plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.show()


# -----------------------------
# 3. Tenure vs Churn
# -----------------------------

print("\nTenure vs Churn:")

df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[0, 12, 24, 48, 72],
    labels=["0-12", "13-24", "25-48", "49-72"],
    include_lowest=True
)

tenure_churn = pd.crosstab(
    df["tenure_group"],
    df["Churn"],
    normalize="index"
) * 100

print(tenure_churn)

sns.countplot(data=df, x="tenure_group", hue="Churn")

plt.title("Customer Churn by Tenure")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")

plt.show()