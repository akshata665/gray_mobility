"""
Part 4A: API Service
FastAPI endpoint accepting patient vitals → returns anomaly flag, risk score, confidence.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List
import numpy as np
import pandas as pd
import joblib
import os
import sys

# allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.risk_scoring import compute_risk_score, THRESHOLDS

app = FastAPI(
    title="Gray Mobility – Smart Ambulance Vitals API",
    description="Real-time anomaly detection and risk scoring for ambulance patient vitals.",
    version="1.0.0",
)

# ── load model at startup ─────────────────────────────────────────────────────

MODEL_PATH  = os.path.join(os.path.dirname(__file__), "models", "isolation_forest.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "models", "scaler.pkl")

_model  = None
_scaler = None

@app.on_event("startup")
def load_model():
    global _model, _scaler
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        _model  = joblib.load(MODEL_PATH)
        _scaler = joblib.load(SCALER_PATH)
        print("Model loaded successfully.")
    else:
        print("WARNING: Model files not found. Run train_pipeline.py first.")


# ── request / response schemas ────────────────────────────────────────────────

class VitalReading(BaseModel):
    heart_rate:  float = Field(..., description="Heart rate in bpm", example=82.0)
    spo2:        float = Field(..., description="SpO₂ percentage", example=97.5)
    sbp:         float = Field(..., description="Systolic blood pressure mmHg", example=118.0)
    dbp:         float = Field(..., description="Diastolic blood pressure mmHg", example=76.0)
    motion:      float = Field(0.2, description="Motion sensor value (0–5+)", example=0.3)


class VitalWindow(BaseModel):
    """A short window of readings (recommended: last 30 seconds)."""
    patient_id:  str               = Field(..., example="P001")
    readings:    List[VitalReading] = Field(..., min_items=5, max_items=120)


class AlertResponse(BaseModel):
    patient_id:    str
    anomaly_flag:  bool
    alert_level:   str         # NORMAL / WATCH / WARNING / CRITICAL
    risk_score:    float       # 0–10
    confidence:    float       # 0–1
    suppressed:    bool
    explanation:   str
    components:    dict


# ── helper: convert readings to DataFrame ────────────────────────────────────

def readings_to_df(readings: List[VitalReading]) -> pd.DataFrame:
    rows = [r.dict() for r in readings]
    df = pd.DataFrame(rows)
    # add clean columns (no artifact removal at inference time; trust incoming data)
    df["heart_rate_clean"] = df["heart_rate"]
    df["spo2_clean"]       = df["spo2"]
    return df


def ml_confidence(df: pd.DataFrame) -> float:
    """Run isolation forest on last reading's aggregated features."""
    if _model is None or _scaler is None:
        return 0.5   # fallback if model not loaded

    from scripts.anomaly_detection import build_features
    feats  = build_features(df)
    scaled = _scaler.transform(feats)
    scores = _model.score_samples(scaled)
    raw    = scores[-1]
    # normalise to [0,1]: lower raw score = more anomalous = higher conf
    all_scores = _model.score_samples(_scaler.transform(build_features(df)))
    lo, hi = all_scores.min(), all_scores.max()
    conf = 1.0 - (raw - lo) / max(hi - lo, 1e-9)
    return float(np.clip(conf, 0, 1))


# ── endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/predict", response_model=AlertResponse)
def predict(payload: VitalWindow):
    """
    Accepts a window of vital readings and returns:
    - anomaly_flag: whether an anomaly is detected
    - alert_level: NORMAL / WATCH / WARNING / CRITICAL
    - risk_score: 0–10 composite score
    - confidence: ML model confidence
    - explanation: human-readable reasoning
    """
    if len(payload.readings) < 5:
        raise HTTPException(status_code=422, detail="Need at least 5 readings.")

    df   = readings_to_df(payload.readings)
    conf = ml_confidence(df)
    result = compute_risk_score(df, conf)

    return AlertResponse(
        patient_id   = payload.patient_id,
        anomaly_flag = result["alert_level"] in ("WARNING", "CRITICAL"),
        alert_level  = result["alert_level"],
        risk_score   = result["risk_score"],
        confidence   = result["confidence"],
        suppressed   = result["suppressed"],
        explanation  = result["explanation"],
        components   = result["components"],
    )


@app.get("/thresholds")
def thresholds():
    """Return clinical thresholds used in risk scoring."""
    return {
        k: {"low_critical": v[0], "low_warning": v[1], "high_warning": v[2], "high_critical": v[3]}
        for k, v in THRESHOLDS.items()
    }


# ── run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
