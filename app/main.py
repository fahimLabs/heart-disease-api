import os
from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
from app.schemas import HeartInput

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.normpath(os.path.join(
    BASE_DIR, "..", "model", "heart_model.joblib"))

if not os.path.isfile(MODEL_PATH):
    raise RuntimeError(f"Model file not found at {MODEL_PATH}")

try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:
    raise RuntimeError(
        f"Failed to load model from {MODEL_PATH}: {exc}") from exc


@app.get("/")
def root():
    return {
        "message": "Heart Disease Model API",
        "routes": ["/health", "/info", "/predict", "/docs", "/redoc"]
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"message": "Heart Disease Model API"}


@app.post("/predict")
def predict(data: HeartInput):
    input_data = np.array([[
        data.age,
        data.sex,
        data.cp,
        data.trestbps,
        data.chol,
        data.fbs,
        data.restecg,
        data.thalach,
        data.exang,
        data.oldpeak,
        data.slope,
        data.ca,
        data.thal,
    ]])

    try:
        result = model.predict(input_data)[0]
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Prediction failed: {exc}") from exc

    return {"heart_disease": bool(result)}
