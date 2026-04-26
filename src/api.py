from fastapi import FastAPI
import pandas as pd
import joblib
from pathlib import Path

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "model" / "model.pkl"
model = joblib.load(MODEL_PATH)

@app.get("/")
def home():
    return {"message": "Patient Risk Predictor API is running"}

@app.get("/predict")
def predict(
    age: int,
    gender: int,
    prior_admission: int,
    comorbidity_score: int,
    length_of_stay: int
):
    new_data = pd.DataFrame({
        "age": [age],
        "gender": [gender],
        "prior_admission": [prior_admission],
        "comorbidity_score": [comorbidity_score],
        "length_of_stay": [length_of_stay]
    })

    prediction = model.predict(new_data)[0]
    probability = model.predict_proba(new_data)[0].tolist()

    return {
        "input": {
            "age": age,
            "gender": gender,
            "prior_admission": prior_admission,
            "comorbidity_score": comorbidity_score,
            "length_of_stay": length_of_stay
        },
        "prediction": int(prediction),
        "probability": probability
    }