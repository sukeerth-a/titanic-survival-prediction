"""
Titanic Survival Prediction
----------------------------
Predict whether a passenger survived the Titanic disaster using
Logistic Regression.

Steps:
1. Load the Titanic dataset (via seaborn).
2. Data cleaning and feature engineering.
3. One-Hot Encoding for categorical variables.
4. Train a Logistic Regression model.
5. Evaluate using accuracy, precision, recall, and confusion matrix.
"""

import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

# ----------------------------------------------------------------------
# 1. Load the Titanic dataset
# ----------------------------------------------------------------------
df = sns.load_dataset("titanic")
print("Initial shape:", df.shape)
print(df.head())

# ----------------------------------------------------------------------
# 2. Data cleaning and feature engineering
# ----------------------------------------------------------------------
# Drop columns that are redundant, mostly empty, or not useful for prediction
df = df.drop(columns=["deck", "embark_town", "alive", "class", "who", "adult_male"])

# Fill missing values
df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

# Feature engineering: family size and is_alone
df["family_size"] = df["sibsp"] + df["parch"] + 1
df["is_alone"] = (df["family_size"] == 1).astype(int)

# Drop rows where target is missing (shouldn't be any, but just in case)
df = df.dropna(subset=["survived"])

print("\nMissing values after cleaning:\n", df.isnull().sum())

# ----------------------------------------------------------------------
# 3. Convert categorical variables using One-Hot Encoding
# ----------------------------------------------------------------------
categorical_cols = ["sex", "embarked", "pclass"]
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print("\nColumns after encoding:\n", df.columns.tolist())

# ----------------------------------------------------------------------
# 4. Train a Logistic Regression model
# ----------------------------------------------------------------------
X = df.drop(columns=["survived"])
y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ----------------------------------------------------------------------
# 5. Evaluate using accuracy, precision, recall, and confusion matrix
# ----------------------------------------------------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n===== Model Evaluation =====")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Plot confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Did Not Survive", "Survived"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix - Titanic Survival Prediction")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("\nConfusion matrix plot saved as 'confusion_matrix.png'")
