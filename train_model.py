"""
Trains the logistic regression diabetes model — same steps as the class notebook
(logistic_regression.ipynb), just moved into a plain script so it can be re-run
any time and so app.py can load the saved files.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# 1. Load data
df = pd.read_csv("diabetes_dataset.csv")

# 2. Split features / target
X = df.drop(columns=["Outcome"])
y = df["Outcome"]

FEATURE_COLUMNS = list(X.columns)  # keep the exact order used for training

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train
model = LogisticRegression(penalty="l2", C=0.6, solver="lbfgs")
model.fit(X_train_scaled, y_train)

# 5. Evaluate
y_pred = model.predict(X_test_scaled)
print("Diabetes Dataset Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# 6. Save model + scaler + column order for the Streamlit app
joblib.dump(model, "logistic_regression_model.joblib")
joblib.dump(scaler, "diabees_scaler.joblib")
joblib.dump(FEATURE_COLUMNS, "feature_columns.joblib")

print("\nSaved: logistic_regression_model.joblib, diabees_scaler.joblib, feature_columns.joblib")
