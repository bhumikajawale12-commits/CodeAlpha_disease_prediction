# Disease Prediction from Medical Data (Heart, Diabetes, Breast Cancer)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

import joblib

# ----------------------------
# Load and merge datasets
# ----------------------------
# Load each dataset
heart = pd.read_csv("heart.csv")
diabetes = pd.read_csv("diabetes.csv")
breast_cancer = pd.read_csv("breast_cancer.csv")

# Ensure target column is consistent
heart.rename(columns={'target': 'class'}, inplace=True)
diabetes.rename(columns={'Outcome': 'class'}, inplace=True)
breast_cancer.rename(columns={'class': 'class'}, inplace=True)

# Merge datasets vertically (concatenate)
data = pd.concat([heart, diabetes, breast_cancer], ignore_index=True, sort=False)

# Replace '?' with NaN
data.replace('?', np.nan, inplace=True)

# Convert all columns to numeric where possible
for col in data.columns:
    data[col] = pd.to_numeric(data[col], errors='ignore')

# Fill missing values with median
data.fillna(data.median(numeric_only=True), inplace=True)

unique_classes = sorted(data['class'].unique())
class_mapping = {cls: idx for idx, cls in enumerate(unique_classes)}
data['class'] = data['class'].map(class_mapping)

print("Dataset Shape:", data.shape)
print(data.head())

print("\nMissing Values:\n", data.isnull().sum())

# ----------------------------
# Features and target
# ----------------------------
X = data.drop('class', axis=1)
y = data['class']

# ----------------------------
# Train-test split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# Feature scaling
# ----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------------------------
# Model Training
# ----------------------------

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# SVM
svm = SVC(probability=True)
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)

# Random Forest
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# XGBoost
xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)

# ----------------------------
# Evaluate models
# ----------------------------
models = {
    "Logistic Regression": lr_pred,
    "SVM": svm_pred,
    "Random Forest": rf_pred,
    "XGBoost": xgb_pred
}

print("\nMODEL PERFORMANCE\n")
for model_name, pred in models.items():
    acc = accuracy_score(y_test, pred)
    print(f"{model_name} Accuracy: {acc:.2f}")
    print(classification_report(y_test, pred))

# ----------------------------
# Save best model and scaler
# ----------------------------
joblib.dump(rf, "trained_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Best Model Saved as trained_model.pkl")
print("Scaler Saved as scaler.pkl")

# ----------------------------
# Prediction function
# ----------------------------
def predict_disease(input_data):
    """
    input_data: list or numpy array of feature values
    Returns: prediction string
    """
    input_data = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_data)
    prediction = rf.predict(input_scaled)

    if prediction[0] == 1:
        return "Disease Detected"
    else:
        return "No Disease"

# Example prediction
example_patient = X.iloc[0].values
print("\nPatient Prediction:", predict_disease(example_patient))
