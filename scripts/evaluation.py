"""
Part 3: Alert Quality Evaluation
- Metrics: precision, recall, false alert rate, alert latency
- Failure analysis: 3 failure cases
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os


# ── metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, timestamps=None):
    tp = int(np.logical_and(y_true == 1, y_pred == 1).sum())
    fp = int(np.logical_and(y_true == 0, y_pred == 1).sum())
    fn = int(np.logical_and(y_true == 1, y_pred == 0).sum())
    tn = int(np.logical_and(y_true == 0, y_pred == 0).sum())

    precision   = tp / max(tp + fp, 1)
    recall      = tp / max(tp + fn, 1)
    f1          = 2 * precision * recall / max(precision + recall, 1e-9)
    false_alert = fp / max(fp + tn, 1)    # false alert rate

    # alert latency: seconds from first true anomaly to first correct detection
    latency = None
    if y_true.sum() > 0:
        first_true = int(np.argmax(y_true))
        later = y_pred[first_true:]
        if later.sum() > 0:
            latency = int(np.argmax(later))   # seconds

    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision":      round(precision,   3),
        "recall":         round(recall,      3),
        "f1":             round(f1,          3),
        "false_alert_rate": round(false_alert, 3),
        "alert_latency_sec": latency,
    }


def print_metrics(pid, metrics):
    print(f"\n── {pid} ─────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:25s}: {v}")


# ── failure analysis ──────────────────────────────────────────────────────────

FAILURE_CASES = [
    {
        "id": "FC-1",
        "title": "False Negatives During Gradual Deterioration",
        "description": (
            "In the distress scenario (P002), early-stage decline (first 5 min of "
            "deterioration) is missed because individual vital values still appear within "
            "normal limits. The Isolation Forest scores the window as 'normal' since the "
            "feature distribution hasn't shifted far enough yet."
        ),
        "root_cause": "Model trained on short stable baseline; gradual trends not captured in static 30s window.",
        "improvement": (
            "Use a longer lookback window (5–10 min) for trend features. "
            "Add a dedicated trend-alarm rule: if SpO2 drops >2% over 5 min → WATCH. "
            "Consider LSTM/autoencoder for temporal context."
        ),
    },
    {
        "id": "FC-2",
        "title": "False Positives During High-Motion Phases",
        "description": (
            "In the artifact scenario (P003), large motion events cause HR spikes and SpO2 "
            "drops that trigger CRITICAL alerts. Even with artifact suppression active, "
            "some spikes pass the threshold before motion is detected."
        ),
        "root_cause": "Motion detection is reactive (uses diff), not predictive. Alert fires before suppression.",
        "improvement": (
            "Implement a 3-second motion anticipation buffer. "
            "Use IMU/accelerometer data (if available) as a leading indicator. "
            "Apply Kalman filter on SpO2 to smooth out transient motion dips."
        ),
    },
    {
        "id": "FC-3",
        "title": "Missing Data Segments Causing Score Inflation",
        "description": (
            "NaN segments (missing vitals) are forward-filled during interpolation. "
            "When the interpolated value differs substantially from the next real reading, "
            "the computed 'trend' feature shows a sharp artificial change, inflating the "
            "risk score and triggering spurious alerts."
        ),
        "root_cause": "Interpolation cannot know future values; abrupt join creates artificial gradient.",
        "improvement": (
            "Flag interpolated windows with a 'data_quality=LOW' marker. "
            "Suppress risk score computation during and for 10s after any NaN segment. "
            "Alert paramedic about sensor disconnection separately from clinical alert."
        ),
    },
]


def print_failure_analysis():
    print("\n" + "="*60)
    print("FAILURE ANALYSIS")
    print("="*60)
    for fc in FAILURE_CASES:
        print(f"\n[{fc['id']}] {fc['title']}")
        print(f"  Description : {fc['description']}")
        print(f"  Root Cause  : {fc['root_cause']}")
        print(f"  Improvement : {fc['improvement']}")


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_evaluation(results, df, out_dir="plots"):
    """Plot anomaly predictions vs ground truth for each patient."""
    os.makedirs(out_dir, exist_ok=True)

    for pid, res in results.items():
        group = df[df["patient_id"] == pid].reset_index(drop=True)
        t     = np.arange(len(group)) / 60

        fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
        fig.suptitle(f"Anomaly Detection Evaluation — {pid} ({res['scenario']})",
                     fontsize=12, fontweight="bold")

        # HR
        ax = axes[0]
        ax.plot(t, group["heart_rate"], color="tomato", lw=0.8, label="HR")
        ax.set_ylabel("Heart Rate")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        # SpO2
        ax = axes[1]
        ax.plot(t, group["spo2"], color="steelblue", lw=0.8, label="SpO₂")
        ax.axhline(90, ls="--", color="red", lw=0.7, label="SpO₂=90 threshold")
        ax.set_ylabel("SpO₂ (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        # predictions
        ax = axes[2]
        y_pred = res["y_pred"]
        y_true = res["y_true"]
        ax.fill_between(t, 0, y_true,  alpha=0.35, color="red",   label="True anomaly")
        ax.fill_between(t, 0, y_pred,  alpha=0.35, color="orange",label="Predicted anomaly")
        ax.plot(t, res["y_conf"], color="purple", lw=0.8, alpha=0.7, label="Confidence")
        ax.set_ylabel("Anomaly / Confidence")
        ax.set_xlabel("Time (min)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        plt.tight_layout()
        path = os.path.join(out_dir, f"eval_{pid}.png")
        plt.savefig(path, dpi=130)
        plt.close()
        print(f"Saved {path}")


def run_evaluation(results, df):
    all_metrics = {}
    for pid, res in results.items():
        m = compute_metrics(res["y_true"], res["y_pred"])
        print_metrics(pid, m)
        all_metrics[pid] = m

    print_failure_analysis()
    plot_evaluation(results, df)

    metrics_df = pd.DataFrame(all_metrics).T
    metrics_df.to_csv("data/evaluation_metrics.csv")
    print("\nMetrics saved to data/evaluation_metrics.csv")
    return all_metrics


if __name__ == "__main__":
    print("Run via train_pipeline.py for full evaluation.")
