from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import uvicorn


# Load model and scaler once at startup (not per request)
try:
    model  = joblib.load("models/isolation_forest.pkl")
    scaler = joblib.load("models/scaler.pkl")
    print("Model loaded successfully")
except FileNotFoundError:
    raise RuntimeError("Models not found. Run anomaly_model.py first.")


app = FastAPI(
    title="Gray Mobility — Vitals Anomaly API",
    description="Real-time anomaly detection for ambulance patient vitals",
    version="1.0.0"
)


class VitalsInput(BaseModel):
    hr: float
    spo2: float
    sbp: float
    dbp: float
    motion: float


class PredictionOutput(BaseModel):
    anomaly_flag: bool
    risk_score: float
    triage: str
    confidence: float
    message: str


def compute_risk(hr, spo2, sbp, dbp, confidence):
    score = 0.0

    if spo2 < 80:
        score += 40
    elif spo2 < 85:
        score += 30
    elif spo2 < 90:
        score += 20
    elif spo2 < 94:
        score += 10

    if hr > 140 or hr < 40:
        score += 25
    elif hr > 120 or hr < 50:
        score += 15
    elif hr > 100 or hr < 60:
        score += 7

    if sbp < 80 or sbp > 180:
        score += 20
    elif sbp < 90 or sbp > 160:
        score += 12
    elif sbp < 100 or sbp > 140:
        score += 5

    if dbp < 50 or dbp > 110:
        score += 10
    elif dbp < 60 or dbp > 100:
        score += 5

    score += round(float(confidence) * 5, 1)
    return min(round(score, 1), 100.0)


@app.get("/health")
def health():
    return {"status": "ok", "model": "IsolationForest v1.0"}


@app.post("/predict", response_model=PredictionOutput)
def predict(vitals: VitalsInput):
    """
    Accepts a single vitals reading and returns anomaly detection result.

    Note: In production this should accept a 30-second window.
    For demo, single-point inference is used with zeroed trend features.
    """
    features = np.array([[
        vitals.hr,     0.5,  vitals.hr - 5,  vitals.hr + 5,  0.0,
        vitals.spo2,   0.3,  vitals.spo2 - 1, 0.0,
        vitals.sbp,    0.0,  vitals.dbp,
        vitals.motion, vitals.motion,
        vitals.sbp - vitals.dbp,
        vitals.hr / (vitals.spo2 + 1e-6)
    ]])

    try:
        scaled    = scaler.transform(features)
        raw_pred  = model.predict(scaled)[0]
        raw_score = model.decision_function(scaled)[0]
        confidence = float(np.clip(1 - (raw_score + 1) / 2, 0, 1))
        is_anomaly = (raw_pred == -1)

    except Exception as e:
        raise HTTPException(status_code=500, detail="Model error: {}".format(str(e)))

    risk   = compute_risk(vitals.hr, vitals.spo2, vitals.sbp, vitals.dbp, confidence)
    triage = "CRITICAL" if risk >= 70 else "WARNING" if risk >= 40 else "NORMAL"

    messages = {
        "CRITICAL": "Immediate intervention required. Alert paramedic.",
        "WARNING":  "Patient deteriorating. Increase monitoring frequency.",
        "NORMAL":   "Vitals within acceptable range."
    }

    return PredictionOutput(
        anomaly_flag=bool(is_anomaly),
        risk_score=risk,
        triage=triage,
        confidence=round(confidence, 3),
        message=messages[triage]
    )


if __name__ == "__main__":
    uvicorn.run("app_api:app", host="0.0.0.0", port=8000, reload=True, app_dir="src")