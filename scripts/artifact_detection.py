"""
Part 1B: Artifact Detection
Handles: motion-induced SpO2 drops, HR spikes from bumps, missing data segments.
Produces before/after plots.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os


# ── detection helpers ────────────────────────────────────────────────────────

def detect_motion_artifacts(df, motion_thresh=1.2, spo2_drop_thresh=4.0, hr_spike_thresh=30):
    """
    Returns a boolean Series where True = likely artifact sample.
    Rules:
      1. High motion AND simultaneous SpO2 drop  → SpO2 artifact
      2. High motion AND sudden HR jump          → HR spike artifact
      3. NaN values                              → missing data artifact
    """
    artifact = pd.Series(False, index=df.index)

    # Rule 1 – motion + SpO2 drop
    spo2_diff = df["spo2"].diff().abs()
    motion_high = df["motion"] > motion_thresh
    artifact |= (motion_high & (spo2_diff > spo2_drop_thresh))

    # Rule 2 – motion + HR spike
    hr_diff = df["heart_rate"].diff().abs()
    artifact |= (motion_high & (hr_diff > hr_spike_thresh))

    # Rule 3 – NaN
    artifact |= df["heart_rate"].isna() | df["spo2"].isna()

    return artifact


def clean_signal(series, artifact_mask, method="interpolate"):
    """Replace artifact samples; options: interpolate / forward-fill."""
    cleaned = series.copy()
    cleaned[artifact_mask] = np.nan

    if method == "interpolate":
        cleaned = cleaned.interpolate(method="linear", limit=30)
    cleaned = cleaned.ffill().bfill()
    return cleaned


def process_patient(df_patient):
    """Detect and clean artifacts for one patient."""
    artifact_mask = detect_motion_artifacts(df_patient)

    df_clean = df_patient.copy()
    df_clean["artifact"] = artifact_mask.astype(int)
    df_clean["heart_rate_clean"] = clean_signal(df_patient["heart_rate"], artifact_mask)
    df_clean["spo2_clean"] = clean_signal(df_patient["spo2"], artifact_mask)

    pct = artifact_mask.mean() * 100
    print(f"  {df_patient['patient_id'].iloc[0]}: {artifact_mask.sum()} artifact samples ({pct:.1f}%)")
    return df_clean


# ── plotting ─────────────────────────────────────────────────────────────────

def plot_before_after(df_patient, out_dir="plots"):
    os.makedirs(out_dir, exist_ok=True)
    pid = df_patient["patient_id"].iloc[0]
    sc  = df_patient["scenario"].iloc[0]
    t   = np.arange(len(df_patient)) / 60  # minutes

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Artifact Detection — {pid} ({sc})", fontsize=13, fontweight="bold")

    for ax, raw_col, clean_col, title, color in [
        (axes[0, 0], "heart_rate", "heart_rate_clean", "Heart Rate (bpm)", "tomato"),
        (axes[0, 1], "spo2",       "spo2_clean",       "SpO₂ (%)",         "steelblue"),
        (axes[1, 0], "sbp",        "sbp",              "Systolic BP (mmHg)","darkorange"),
        (axes[1, 1], "motion",     "motion",           "Motion Signal",    "gray"),
    ]:
        ax.plot(t, df_patient[raw_col], alpha=0.45, color=color, label="Raw", linewidth=0.8)
        if clean_col != raw_col and clean_col in df_patient.columns:
            ax.plot(t, df_patient[clean_col], color="black", label="Cleaned", linewidth=1.0)

        # shade artifact regions
        art = df_patient["artifact"] == 1
        if art.any():
            ax.fill_between(t, ax.get_ylim()[0], ax.get_ylim()[1],
                            where=art, alpha=0.18, color="red", label="Artifact")

        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Time (min)")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, f"artifact_{pid}.png")
    plt.savefig(path, dpi=130)
    plt.close()
    print(f"  Saved {path}")


# ── main ─────────────────────────────────────────────────────────────────────

def run_artifact_detection(csv_path="data/patient_vitals.csv", out_csv="data/patient_vitals_clean.csv"):
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    cleaned_parts = []

    for pid, group in df.groupby("patient_id"):
        print(f"Processing {pid}...")
        group = group.reset_index(drop=True)
        cleaned = process_patient(group)
        plot_before_after(cleaned)
        cleaned_parts.append(cleaned)

    result = pd.concat(cleaned_parts, ignore_index=True)
    result.to_csv(out_csv, index=False)
    print(f"\nCleaned data saved to {out_csv}")
    return result


if __name__ == "__main__":
    run_artifact_detection()
