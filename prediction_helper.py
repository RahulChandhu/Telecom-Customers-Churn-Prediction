import joblib
import pandas as pd

def load_artifacts():
    model = joblib.load("final_churn_model.joblib")
    scaler = joblib.load("scaler.joblib")

    try:
        features = list(model.feature_names_in_)
    except:
        raise ValueError("Model must be trained with pandas DataFrame to include feature_names_in_.")

    return model, scaler, features


def predict_churn(df):
    model, scaler, features = load_artifacts()

    df = df[features]  # ensure correct order

    scaled = scaler.transform(df)
    prob = model.predict_proba(scaled)[0][1]
    pred = int(prob >= 0.5)

    return prob, pred
