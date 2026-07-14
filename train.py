"""Train a Random Forest model to predict diabetes from the Pima dataset.

Usage:
    python train.py

Produces:
    model.joblib  – the fitted pipeline (imputation + scaling + random forest)
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import joblib

DATA_PATH = "data/diabetes.csv"
MODEL_PATH = "model.joblib"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"

# In this dataset a 0 is used as a placeholder for "missing" in these columns
# (a person can't have a glucose or BMI of 0), so we treat those zeros as NaN
# and let the imputer fill them in.
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
    return df


def build_pipeline():
    # Impute the biologically-impossible zeros with the column median.
    preprocess = ColumnTransformer(
        transformers=[
            ("impute", SimpleImputer(strategy="median"), ZERO_AS_MISSING),
        ],
        remainder="passthrough",
    )
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", preprocess), ("rf", model)])


def main():
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]

    print(f"Accuracy: {accuracy_score(y_test, preds):.3f}")
    print(f"ROC AUC : {roc_auc_score(y_test, probs):.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, preds, target_names=["No diabetes", "Diabetes"]))

    # Persist the pipeline plus the column order the app must feed it.
    joblib.dump({"pipeline": pipeline, "features": FEATURES}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
