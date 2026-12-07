
import json
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "artifacts" / "best_model.joblib"
METADATA_PATH = BASE_DIR / "artifacts" / "model_metadata.json"

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r") as file:
    metadata = json.load(file)

features = metadata["features"]
positive_label = metadata["positive_label"]

app = FastAPI(
    title="Employee Attrition Prediction API",
    description="Predict employee attrition using Machine Learning",
    version="1.0"
)

@app.get("/")
def home():
    return {"message": "Employee Attrition Prediction API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(employee: dict):

    missing = [f for f in features if f not in employee]
    extra = [f for f in employee if f not in features]

    if missing or extra:
        raise HTTPException(
            status_code=400,
            detail={
                "missing_features": missing,
                "unexpected_features": extra
            }
        )

    try:
        input_data = pd.DataFrame(
            [[employee[f] for f in features]],
            columns=features
        )

        prediction = str(model.predict(input_data)[0])

        message = (
            "Employee may leave the company"
            if prediction == positive_label
            else "Employee is unlikely to leave"
        )

        return {
            "prediction": prediction,
            "message": message,
            "selected_model": metadata["selected_model"]
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
