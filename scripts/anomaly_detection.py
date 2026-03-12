"""
Part 2A: Anomaly Detection Model
Uses sliding-window features + Isolation Forest for early warning signals.
Also includes a statistical Z-score baseline for comparison.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score
import joblib
import os

# ── windowing & feature extraction ──────────────────────────────────────────

WINDOW_SEC   = 30   # 30-second rolling window
STEP_SEC     = 5    # step / stride in seconds


def rolling_features(series, w):
    """Return mean, std, min, max, trend (slope proxy) over window w."""
    rm   = series.rolling(w, min_periods=w//2).mean()
    rs   = series.rolling(w, min_periods=w//2).std().fillna(0)
    rmin = series.rolling(w, min_periods=w//2).min()
    rmax = series.rolling(w, min_periods=w//2).max()
    # trend: difference between last and first value in window
    rtr  = series.diff(w).fillna(0)
    return rm, rs, rmin, rmax, rtr


def build_features(df):
    """
    Feature matrix for one patient.
    Uses CLEANED signals where available.
    """
    hr   = df["heart_rate_clean"]  if "heart_rate_clean"  in df.columns else df["heart_rate"]
    spo2 = df["spo2_clean"]        if "spo2_clean"        in df.columns else df["spo2"]
    sbp  = df["sbp"]
    dbp  = df["dbp"]
    mot  = df["motion"]

    w = WINDOW_SEC
    feats = pd.DataFrame(index=df.index)

    for sig, name in [(hr,"hr"), (spo2,"spo2"), (sbp,"sbp"), (dbp,"dbp")]:
        rm, rs, rmin, rmax, rtr = rolling_features(sig, w)
        feats[f"{name}_mean"]  = rm
        feats[f"{name}_std"]   = rs
        feats[f"{name}_min"]   = rmin
        feats[f"{name}_max"]   = rmax
        feats[f"{name}_trend"] = rtr

    # cross-signal features
    feats["pulse_pressure"]  = sbp - dbp
    feats["hr_spo2_product"] = hr * spo2          # drops when both worsen
    feats["motion_mean"]     = mot.rolling(w, min_periods=1).mean()

    return feats.bfill().ffill().fillna(0)


# ── Isolation Forest ─────────────────────────────────────────────────────────

def train_isolation_forest(X_train, contamination=0.08):
    """Train on the STABLE patient; contamination ≈ expected anomaly fraction."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)
    return model, scaler


def predict_anomalies(model, scaler, X):
    """Returns binary labels (1=anomaly) and raw scores."""
    X_scaled = scaler.transform(X)
    raw_scores = model.score_samples(X_scaled)        # lower = more anomalous
    preds = (model.predict(X_scaled) == -1).astype(int)
    # normalise score to [0,1] confidence
    conf = 1 - (raw_scores - raw_scores.min()) / (np.ptp(raw_scores) + 1e-9)
    return preds, conf


# ── Z-score baseline ──────────────────────────────────────────────────────────

def zscore_anomaly(df, col, threshold=3.0):
    s = df[col] if col in df.columns else pd.Series(dtype=float)
    z = (s - s.mean()) / (s.std() + 1e-9)
    return (z.abs() > threshold).astype(int)


# ── main training pipeline ────────────────────────────────────────────────────

def train_and_evaluate(csv_path="data/patient_vitals_clean.csv"):
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    df = df.sort_values(["patient_id", "timestamp"]).reset_index(drop=True)

    results = {}
    for pid, group in df.groupby("patient_id"):
        group = group.reset_index(drop=True)
        X = build_features(group)
        y_true = group["label"].values

        scenario = group["scenario"].iloc[0]
        print(f"\n{'='*50}")
        print(f"Patient {pid} | Scenario: {scenario}")

        if scenario == "stable":
            # use stable patient to train the model
            model, scaler = train_isolation_forest(X)
            os.makedirs("models", exist_ok=True)
            joblib.dump(model,  "models/isolation_forest.pkl")
            joblib.dump(scaler, "models/scaler.pkl")
            print("  Trained on stable patient — model saved.")
            y_pred, conf = predict_anomalies(model, scaler, X)
        else:
            # load model trained on stable patient
            model  = joblib.load("models/isolation_forest.pkl")
            scaler = joblib.load("models/scaler.pkl")
            y_pred, conf = predict_anomalies(model, scaler, X)

        # metrics
        if y_true.sum() > 0:
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec  = recall_score(y_true,  y_pred, zero_division=0)
            f1   = f1_score(y_true,      y_pred, zero_division=0)
            far  = (y_pred[y_true == 0].sum()) / max((y_true == 0).sum(), 1)
            print(f"  Precision={prec:.3f}  Recall={rec:.3f}  F1={f1:.3f}  FAR={far:.3f}")
        else:
            prec = rec = f1 = 0
            far = y_pred.mean()
            print(f"  No true anomalies — False Alert Rate={far:.3f}")

        # latency: first sample flagged after first true anomaly
        latency = None
        first_true = np.argmax(y_true) if y_true.sum() > 0 else None
        if first_true is not None:
            later_preds = y_pred[first_true:]
            if later_preds.sum() > 0:
                latency = int(np.argmax(later_preds))  # seconds

        results[pid] = {
            "scenario": scenario,
            "precision": prec,
            "recall":    rec,
            "f1":        f1,
            "far":       far,
            "alert_latency_sec": latency,
            "y_pred":    y_pred,
            "y_conf":    conf,
            "y_true":    y_true,
            "features":  X,
        }

    return results, df


if __name__ == "__main__":
    train_and_evaluate()
