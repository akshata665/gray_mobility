"""
train_pipeline.py
End-to-end training pipeline:
  1. Generate synthetic data
  2. Detect & clean artifacts
  3. Train anomaly detection model
  4. Score patients
  5. Evaluate and save plots
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from scripts.generate_data      import generate_all
from scripts.artifact_detection import run_artifact_detection
from scripts.anomaly_detection  import train_and_evaluate
from scripts.risk_scoring       import score_patient_stream
from scripts.evaluation         import run_evaluation

def main():
    print("="*60)
    print("GRAY MOBILITY – SMART AMBULANCE ML PIPELINE")
    print("="*60)

    # Step 1 – data generation
    print("\n[1/4] Generating synthetic patient data...")
    generate_all()

    # Step 2 – artifact detection
    print("\n[2/4] Detecting and cleaning artifacts...")
    run_artifact_detection()

    # Step 3 – train model + anomaly detection
    print("\n[3/4] Training anomaly detection model and evaluating...")
    results, df = train_and_evaluate(csv_path="data/patient_vitals_clean.csv")

    # Step 4 – risk scoring per patient
    print("\n[4/4] Computing risk scores...")
    all_scored = []
    for pid, res in results.items():
        group = df[df["patient_id"]==pid].reset_index(drop=True)
        scored = score_patient_stream(group, res["y_conf"])
        all_scored.append(scored)
        print(f"  {pid}: alert distribution —")
        print(scored["alert_level"].value_counts().to_string())

    pd.concat(all_scored).to_csv("data/risk_scores.csv", index=False)

    # Step 5 – evaluation
    print("\n[5/5] Running full evaluation...")
    run_evaluation(results, df)

    print("\n✅ Pipeline complete. Check data/ and plots/ folders.")

if __name__ == "__main__":
    main()
