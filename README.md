# Diabetes Risk Predictor

A simple Random Forest model + Streamlit app that predicts diabetes risk from
patient health metrics, trained on the Pima Indians Diabetes dataset
(`data/diabetes.csv`).

## Setup

```bash
pip install -r requirements.txt
```

## Train the model

```bash
python train.py
```

This trains the Random Forest, prints evaluation metrics (~75% accuracy,
~0.82 ROC AUC on a held-out test set), and saves `model.joblib`.

## Run the app

```bash
streamlit run app.py
```

Enter the patient's details in the browser UI and click **Predict** to see the
estimated diabetes risk.

## Notes

- In this dataset, `0` is used as a placeholder for missing values in several
  columns (Glucose, BloodPressure, SkinThickness, Insulin, BMI). The training
  pipeline treats those zeros as missing and imputes the column median.
- This is a demo for educational purposes and is **not** medical advice.
