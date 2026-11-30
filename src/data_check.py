import pandas as pd

df = pd.read_csv("data/Telco-Customer-Churn.csv")

churn_rate = pd.crosstab(
    df["InternetService"],
    df["Churn"],
    normalize="index"
) * 100

print(churn_rate)