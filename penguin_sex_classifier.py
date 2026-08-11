"""
Predicts the biological sex of a penguin (male/female) from physical
measurements and species.

Author: Mohammad Hassam Makki
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Load Data
df = sns.load_dataset("penguins")

# EDA
print("Shape:", df.shape)
print(df.info())
print(df.isnull().sum())

numeric_cols = df.select_dtypes(include="number").columns

for col in numeric_cols:
    print(f"\n{col}")
    print(df.groupby(["species", "sex"])[col].mean())

for col in numeric_cols:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="species", y=col, hue="sex")
    plt.title(f"{col} by Species and Sex")
    # plt.savefig(f"images/{col}_by_species_sex.png", bbox_inches="tight")
    plt.close()

df = df.dropna(subset=["sex"])

df[numeric_cols] = df.groupby("species")[numeric_cols].transform(
    lambda x: x.fillna(x.median())
)

assert df.isnull().sum().sum() == 0, "Unexpected missing values remain."

for col in numeric_cols:
    print(f"\n{col}")
    for species, group in df.groupby("species"):
        q1, q3 = group[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = group[(group[col] < lower) | (group[col] > upper)]
        print(f"  {species}: {len(outliers)} outliers")

# Feature Engineering
df["body_mass_per_flipper"] = (
    df["body_mass_g"] / df["flipper_length_mm"]
)

df["flipper_mass_ratio"] = (
    df["flipper_length_mm"] / df["body_mass_g"]
)

df["body_mass_relative"] = (
    df["body_mass_g"]
    - df.groupby("species")["body_mass_g"].transform("median")
)

for col in [
    "body_mass_per_flipper",
    "body_mass_relative",
    "flipper_mass_ratio",
]:
    print(f"\n{col}")
    print(df.groupby("sex")[col].mean())

X = df.drop("sex", axis=1)
y = df["sex"].map({"Female": 0, "Male": 1})

X = pd.get_dummies(
    X,
    columns=["species", "island"],
    drop_first=True,
    dtype=int
)

# train-test-split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model Training
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

# Metrics
print("\nAccuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# Coefficients
coefficients = pd.DataFrame(
    {
        "feature": X.columns,
        "coefficient": model.coef_[0]
    }
).sort_values("coefficient", ascending=False)

print("\nCoefficients")
print(coefficients)