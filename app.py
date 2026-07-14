"""Streamlit app for predicting diabetes risk with the trained Random Forest.

Run with:
    streamlit run app.py
"""

import os

import numpy as np
import pandas as pd
import streamlit as st
import joblib

MODEL_PATH = "model.joblib"

st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺")


@st.cache_resource
def load_model(path=MODEL_PATH):
    bundle = joblib.load(path)
    return bundle["pipeline"], bundle["features"]


st.title("🩺 Diabetes Risk Predictor")
st.write(
    "Enter the health details below and the model will estimate the likelihood "
    "of diabetes. This is a demo trained on the Pima Indians Diabetes dataset "
    "and is **not** medical advice."
)

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Run `python train.py` first to create model.joblib.")
    st.stop()

pipeline, features = load_model()

st.subheader("Patient information")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
    glucose = st.slider("Glucose (mg/dL)", min_value=40, max_value=250, value=120)
    blood_pressure = st.slider("Blood Pressure (mm Hg)", min_value=30, max_value=140, value=70)
    skin_thickness = st.slider("Skin Thickness (mm)", min_value=0, max_value=100, value=20)

with col2:
    insulin = st.slider("Insulin (mu U/ml)", min_value=0, max_value=900, value=80)
    bmi = st.slider("BMI", min_value=10.0, max_value=70.0, value=32.0, step=0.1)
    dpf = st.slider(
        "Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.47, step=0.01
    )
    age = st.slider("Age", min_value=18, max_value=100, value=33)

# Assemble a single-row frame in the exact column order the pipeline expects.
input_values = {
    "Pregnancies": pregnancies,
    "Glucose": glucose,
    "BloodPressure": blood_pressure,
    "SkinThickness": skin_thickness,
    "Insulin": insulin,
    "BMI": bmi,
    "DiabetesPedigreeFunction": dpf,
    "Age": age,
}
X = pd.DataFrame([[input_values[f] for f in features]], columns=features)

if st.button("Predict", type="primary"):
    proba = float(pipeline.predict_proba(X)[0, 1])
    prediction = int(proba >= 0.5)

    st.subheader("Result")
    if prediction == 1:
        st.error(f"⚠️ Likely diabetic — estimated risk: {proba:.0%}")
    else:
        st.success(f"✅ Likely not diabetic — estimated risk: {proba:.0%}")

    st.progress(proba)
    st.caption(
        "Risk is the model's predicted probability of a positive diabetes outcome. "
        "A threshold of 50% is used for the label."
    )

with st.expander("About this model"):
    st.write(
        "- **Model:** Random Forest (scikit-learn), trained on the Pima Indians "
        "Diabetes dataset.\n"
        "- **Preprocessing:** biologically-impossible zeros (e.g. glucose or BMI of 0) "
        "are treated as missing and filled with the column median.\n"
        "- **Performance:** ~75% accuracy, ~0.82 ROC AUC on a held-out test set.\n"
        "- Retrain any time with `python train.py`."
    )
