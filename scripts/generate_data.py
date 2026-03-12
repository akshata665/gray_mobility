"""
Part 1A: Synthetic Time-Series Data Generation
Generates realistic ambulance patient vitals for 30+ minutes per patient.
Includes: normal transport, distress scenarios, and sensor artifacts.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

# ── constants ────────────────────────────────────────────────────────────────
SAMPLE_RATE = 1          # 1 Hz (one sample per second)
DURATION_MIN = 35        # 35 minutes per patient
N_SAMPLES = DURATION_MIN * 60
PATIENTS = ["P001", "P002", "P003"]

# ── helpers ──────────────────────────────────────────────────────────────────

def smooth(x, w=5):
    kernel = np.ones(w) / w
    return np.convolve(x, kernel, mode="same")


def add_gaussian_noise(signal, std):
    return signal + np.random.normal(0, std, len(signal))


def generate_motion(n):
    """Vehicle vibration + occasional bumps."""
    base = np.abs(np.random.normal(0.2, 0.1, n))      # baseline jitter
    bump_times = np.random.choice(n, size=int(n * 0.02), replace=False)
    base[bump_times] += np.random.uniform(1.5, 4.0, len(bump_times))
    return smooth(base, 3)


def generate_patient(patient_id, scenario):
    """
    Scenarios
    ---------
    'stable'   : routine transport, minor fluctuations
    'distress' : progressive deterioration (cardiac / hypoxia)
    'artifact' : heavy motion artifacts, missing segments
    """
    t = np.arange(N_SAMPLES)
    motion = generate_motion(N_SAMPLES)

    # ── Heart Rate ────────────────────────────────────────────────────────
    if scenario == "stable":
        hr = 75 + 5 * np.sin(2 * np.pi * t / 600) + add_gaussian_noise(np.zeros(N_SAMPLES), 2)
    elif scenario == "distress":
        hr = np.linspace(78, 130, N_SAMPLES) + 8 * np.sin(2 * np.pi * t / 120)
        hr += add_gaussian_noise(np.zeros(N_SAMPLES), 3)
    else:  # artifact
        hr = 80 + 4 * np.sin(2 * np.pi * t / 400) + add_gaussian_noise(np.zeros(N_SAMPLES), 3)

    # motion-induced HR spikes
    hr += motion * 6
    hr = np.clip(hr, 30, 220)

    # ── SpO2 ──────────────────────────────────────────────────────────────
    if scenario == "stable":
        spo2 = 98 + add_gaussian_noise(np.zeros(N_SAMPLES), 0.5)
    elif scenario == "distress":
        spo2 = np.linspace(97, 84, N_SAMPLES) + add_gaussian_noise(np.zeros(N_SAMPLES), 1)
    else:
        spo2 = 97 + add_gaussian_noise(np.zeros(N_SAMPLES), 0.8)

    # motion-induced SpO2 drops
    spo2 -= motion * 3
    spo2 = np.clip(spo2, 50, 100)

    # ── Systolic BP ───────────────────────────────────────────────────────
    if scenario == "stable":
        sbp = 118 + 6 * np.sin(2 * np.pi * t / 800) + add_gaussian_noise(np.zeros(N_SAMPLES), 4)
    elif scenario == "distress":
        sbp = np.linspace(120, 88, N_SAMPLES) + add_gaussian_noise(np.zeros(N_SAMPLES), 5)
    else:
        sbp = 122 + 5 * np.sin(2 * np.pi * t / 700) + add_gaussian_noise(np.zeros(N_SAMPLES), 4)

    sbp = np.clip(sbp, 60, 220)

    # ── Diastolic BP ──────────────────────────────────────────────────────
    if scenario == "stable":
        dbp = 76 + 3 * np.sin(2 * np.pi * t / 800) + add_gaussian_noise(np.zeros(N_SAMPLES), 3)
    elif scenario == "distress":
        dbp = np.linspace(78, 55, N_SAMPLES) + add_gaussian_noise(np.zeros(N_SAMPLES), 4)
    else:
        dbp = 78 + 3 * np.sin(2 * np.pi * t / 700) + add_gaussian_noise(np.zeros(N_SAMPLES), 3)

    dbp = np.clip(dbp, 40, 130)

    # ── Artifact injection ───────────────────────────────────────────────
    if scenario == "artifact":
        # missing data segments (NaN)
        missing_starts = [300, 900, 1500]
        for s in missing_starts:
            hr[s:s+15] = np.nan
            spo2[s:s+15] = np.nan

        # large isolated spikes
        spike_idx = [200, 600, 1200, 1700]
        for idx in spike_idx:
            hr[idx] = np.random.uniform(160, 200)
            spo2[idx] = np.random.uniform(55, 75)

    # ── Ground-truth labels ───────────────────────────────────────────────
    # 1 = true anomaly (not artifact-induced)
    labels = np.zeros(N_SAMPLES, dtype=int)
    if scenario == "distress":
        # deterioration kicks in after 15 min
        labels[900:] = 1
    if scenario == "artifact":
        # true distress in last 10 min
        labels[1500:] = 1

    timestamps = pd.date_range("2024-01-01 08:00:00", periods=N_SAMPLES, freq="1s")

    df = pd.DataFrame({
        "timestamp": timestamps,
        "patient_id": patient_id,
        "scenario": scenario,
        "heart_rate": hr,
        "spo2": spo2,
        "sbp": sbp,
        "dbp": dbp,
        "motion": motion,
        "label": labels,
    })
    return df


def generate_all():
    scenarios = ["stable", "distress", "artifact"]
    dfs = []
    for pid, sc in zip(PATIENTS, scenarios):
        df = generate_patient(pid, sc)
        dfs.append(df)
        print(f"Generated {pid} ({sc}): {len(df)} samples")

    combined = pd.concat(dfs, ignore_index=True)
    os.makedirs("data", exist_ok=True)
    combined.to_csv("data/patient_vitals.csv", index=False)
    print(f"\nSaved data/patient_vitals.csv  ({len(combined)} rows)")
    return combined


if __name__ == "__main__":
    generate_all()
