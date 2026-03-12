"""
Part 2B: Risk Scoring Logic
Combines multiple vitals, trends, and anomaly confidence into a triage score.
Explains suppression / alert logic.
"""

import numpy as np
import pandas as pd


# ── clinical thresholds ───────────────────────────────────────────────────────

THRESHOLDS = {
    # (low_critical, low_warning, high_warning, high_critical)
    "heart_rate":  (40,  50, 110, 140),
    "spo2":        (85,  90,  None, None),   # only lower bounds matter
    "sbp":         (70,  90, 160, 180),
    "dbp":         (40,  50, 100, 110),
}


def threshold_score(value, thresholds):
    """
    Returns 0-3 based on distance from normal range.
    0 = normal, 1 = warning, 2 = high warning, 3 = critical
    """
    lo_crit, lo_warn, hi_warn, hi_crit = thresholds
    if lo_crit is not None and value <= lo_crit:
        return 3
    if hi_crit is not None and value >= hi_crit:
        return 3
    if lo_warn is not None and value <= lo_warn:
        return 2
    if hi_warn is not None and value >= hi_warn:
        return 2
    if lo_crit is not None and value <= lo_crit + (lo_warn - lo_crit) * 1.5:
        return 1
    return 0


def trend_score(series, window=30):
    """
    Returns 0-2 based on deterioration trend.
    Uses rolling slope: large negative = deteriorating.
    """
    if len(series) < window:
        return 0
    recent = series.iloc[-window:]
    slope = np.polyfit(np.arange(len(recent)), recent.ffill().bfill().fillna(0), 1)[0]
    # negative slope in spo2 or bp = bad
    if slope < -0.5:
        return 2
    if slope < -0.2:
        return 1
    return 0


def compute_risk_score(row_window: pd.DataFrame, anomaly_conf: float) -> dict:
    """
    Compute a composite risk score for a time window.

    Parameters
    ----------
    row_window : DataFrame slice (last N seconds)
    anomaly_conf : float in [0,1] from Isolation Forest

    Returns
    -------
    dict with risk_score (0-10), alert_level, confidence, and explanation
    """
    # latest values
    hr   = row_window["heart_rate_clean"].iloc[-1]  if "heart_rate_clean"  in row_window else row_window["heart_rate"].iloc[-1]
    spo2 = row_window["spo2_clean"].iloc[-1]        if "spo2_clean"        in row_window else row_window["spo2"].iloc[-1]
    sbp  = row_window["sbp"].iloc[-1]
    dbp  = row_window["dbp"].iloc[-1]
    mot  = row_window["motion"].mean()

    # NaN guard
    hr   = hr   if pd.notna(hr)   else 80
    spo2 = spo2 if pd.notna(spo2) else 97
    sbp  = sbp  if pd.notna(sbp)  else 120
    dbp  = dbp  if pd.notna(dbp)  else 80

    # ── component scores ──────────────────────────────────────────────────
    s_hr   = threshold_score(hr,   THRESHOLDS["heart_rate"])
    s_spo2 = threshold_score(spo2, THRESHOLDS["spo2"])
    s_sbp  = threshold_score(sbp,  THRESHOLDS["sbp"])
    s_dbp  = threshold_score(dbp,  THRESHOLDS["dbp"])

    # SpO2 and HR have higher clinical weight
    weighted_thresh = (s_spo2 * 3 + s_hr * 2.5 + s_sbp * 2 + s_dbp * 1.5) / 9.0 * 5

    # trend penalty (uses spo2 trend)
    t_spo2 = trend_score(row_window["spo2_clean"] if "spo2_clean" in row_window else row_window["spo2"])
    t_hr   = trend_score(row_window["heart_rate_clean"] if "heart_rate_clean" in row_window else row_window["heart_rate"])
    trend_penalty = (t_spo2 + t_hr) / 4.0 * 2     # 0-2

    # ML anomaly component
    ml_component = anomaly_conf * 3                 # 0-3

    raw_score = weighted_thresh + trend_penalty + ml_component

    # ── artifact suppression ───────────────────────────────────────────────
    suppressed = False
    suppression_reason = None
    if mot > 2.5:
        # High motion — suppress alert, downgrade score
        raw_score *= 0.5
        suppressed = True
        suppression_reason = f"High motion ({mot:.2f}) — possible artifact"

    risk_score = float(np.clip(raw_score, 0, 10))

    # ── alert level ───────────────────────────────────────────────────────
    if risk_score >= 7:
        alert_level = "CRITICAL"
    elif risk_score >= 4.5:
        alert_level = "WARNING"
    elif risk_score >= 2.5:
        alert_level = "WATCH"
    else:
        alert_level = "NORMAL"

    explanation = (
        f"HR={hr:.0f}(s{s_hr}) SpO2={spo2:.1f}(s{s_spo2}) "
        f"SBP={sbp:.0f}(s{s_sbp}) DBP={dbp:.0f}(s{s_dbp}) | "
        f"trend_pen={trend_penalty:.2f} ml_conf={anomaly_conf:.2f}"
    )
    if suppressed:
        explanation += f" | SUPPRESSED: {suppression_reason}"

    return {
        "risk_score":   round(risk_score, 2),
        "alert_level":  alert_level,
        "confidence":   round(anomaly_conf, 3),
        "suppressed":   suppressed,
        "explanation":  explanation,
        "components": {
            "threshold_score": round(weighted_thresh, 2),
            "trend_penalty":   round(trend_penalty,   2),
            "ml_component":    round(ml_component,    2),
        },
    }


def score_patient_stream(df_patient: pd.DataFrame, y_conf: np.ndarray, window=30) -> pd.DataFrame:
    """Apply risk scoring across a patient's stream."""
    records = []
    for i in range(window, len(df_patient)):
        window_df = df_patient.iloc[i-window:i]
        conf      = float(y_conf[i])
        result    = compute_risk_score(window_df, conf)
        result["timestamp"]  = df_patient["timestamp"].iloc[i]
        result["patient_id"] = df_patient["patient_id"].iloc[i]
        result["label"]      = df_patient["label"].iloc[i]
        records.append(result)
    return pd.DataFrame(records)


if __name__ == "__main__":
    import sys, json
    # quick smoke test
    from scripts.generate_data import generate_all
    df = generate_all()
    p = df[df["patient_id"]=="P002"].reset_index(drop=True)
    fake_conf = np.random.uniform(0.3, 0.9, len(p))
    scored = score_patient_stream(p, fake_conf)
    print(scored[["timestamp","risk_score","alert_level","confidence"]].tail(10).to_string())
