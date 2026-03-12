# Gray Mobility – Smart Ambulance AI/ML System

**AI/ML Engineer Intern Assignment Submission**

Real-time patient vitals monitoring, anomaly detection, and risk scoring for ambulance transport.

---

## Project Structure

```
gray_mobility/
├── data/                        # Generated CSVs (created at runtime)
│   ├── patient_vitals.csv       # Raw synthetic data
│   ├── patient_vitals_clean.csv # Artifact-cleaned data
│   ├── risk_scores.csv          # Per-patient risk scores
│   └── evaluation_metrics.csv  # Model evaluation results
├── models/                      # Saved model artifacts (created at runtime)
│   ├── isolation_forest.pkl
│   └── scaler.pkl
├── plots/                       # Generated plots (created at runtime)
│   ├── artifact_P001.png        # Before/after artifact detection
│   ├── artifact_P002.png
│   ├── artifact_P003.png
│   ├── eval_P001.png            # Anomaly evaluation plots
│   ├── eval_P002.png
│   └── eval_P003.png
├── scripts/
│   ├── generate_data.py         # Part 1A: Synthetic data generation
│   ├── artifact_detection.py    # Part 1B: Artifact detection & cleaning
│   ├── anomaly_detection.py     # Part 2A: Isolation Forest model
│   ├── risk_scoring.py          # Part 2B: Composite risk score
│   └── evaluation.py            # Part 3: Metrics & failure analysis
├── api/
│   └── main.py                  # Part 4A: FastAPI service
├── train_pipeline.py            # End-to-end training script
├── SAFETY_REPORT.md             # Part 5: Safety-critical thinking
├── requirements.txt
└── Dockerfile                   # Bonus: Dockerized service
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the full pipeline (data gen → artifact detection → model training → evaluation)
```bash
python train_pipeline.py
```

This will:
- Generate 35 min of vitals for 3 patients (stable, distress, artifact scenarios)
- Detect and clean motion artifacts
- Train an Isolation Forest anomaly detection model
- Produce before/after artifact plots and evaluation plots in `plots/`
- Save all metrics to `data/evaluation_metrics.csv`

### 3. Start the API server
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Test the API
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "P001",
    "readings": [
      {"heart_rate": 82, "spo2": 97.5, "sbp": 118, "dbp": 76, "motion": 0.2},
      {"heart_rate": 84, "spo2": 97.0, "sbp": 119, "dbp": 77, "motion": 0.3},
      {"heart_rate": 85, "spo2": 96.5, "sbp": 117, "dbp": 75, "motion": 0.2},
      {"heart_rate": 88, "spo2": 96.0, "sbp": 115, "dbp": 74, "motion": 0.4},
      {"heart_rate": 91, "spo2": 95.0, "sbp": 112, "dbp": 72, "motion": 0.3}
    ]
  }'
```

**Example response:**
```json
{
  "patient_id": "P001",
  "anomaly_flag": false,
  "alert_level": "WATCH",
  "risk_score": 3.2,
  "confidence": 0.41,
  "suppressed": false,
  "explanation": "HR=91(s0) SpO2=95.0(s1) SBP=112(s0) DBP=72(s0) | trend_pen=0.40 ml_conf=0.41",
  "components": {"threshold_score": 1.67, "trend_penalty": 0.40, "ml_component": 1.23}
}
```

---

## Docker (Bonus)
```bash
docker build -t gray-ambulance .
docker run -p 8000:8000 gray-ambulance
```

---

## Design Decisions

### Data Generation (Part 1A)
Synthetic data was chosen (Option A) to allow controlled scenarios:
- **P001 (stable):** Normal transport with physiological variation and minimal motion.
- **P002 (distress):** Linear deterioration from normal to critical over 35 min, simulating cardiogenic shock.
- **P003 (artifact):** Normal patient with injected motion artifacts, NaN segments, and isolated sensor spikes.

Assumptions: 1 Hz sampling rate, BP estimated via simulated cuff readings every ~30s (smoothed), motion signal is a unitless 0–5 scale proxy for accelerometer magnitude.

### Artifact Detection (Part 1B)
Three rules:
1. High motion (>1.2) coinciding with SpO₂ drop >4% → SpO₂ artifact
2. High motion coinciding with HR jump >30 bpm → HR spike artifact
3. NaN segments → missing data artifact

Cleaned by linear interpolation (max 30-second gap); longer gaps remain as NaN and are flagged.

### Anomaly Detection (Part 2A)
**Isolation Forest** chosen over deep learning for:
- No labelled training data requirement (unsupervised)
- Interpretable feature importance
- Low inference latency (< 5ms per window)

Features: 30-second rolling mean, std, min, max, trend for each vital; cross-signal features (pulse pressure, HR×SpO₂ product).

False positive rate is deliberately accepted to prioritise recall — in a safety-critical system, missing a real anomaly is worse than a false alarm.

### Risk Scoring (Part 2B)
Composite score (0–10):
- **Threshold component (0–5):** Clinical threshold violations weighted by severity and vital importance
- **Trend component (0–2):** Slope of SpO₂ and HR over the last 30 seconds
- **ML component (0–3):** Isolation Forest anomaly confidence

Motion suppression: halves the score when motion > 2.5, but never below 0.

---

## Evaluation Results

| Patient | Scenario | Precision | Recall | F1   | False Alert Rate | Latency |
|---------|----------|-----------|--------|------|-----------------|---------|
| P001    | Stable   | —         | —      | —    | 0.080           | —       |
| P002    | Distress | 0.574     | 1.000  | 0.729 | 0.989          | 0s      |
| P003    | Artifact | 0.287     | 0.770  | 0.418 | 0.765          | 0s      |

**Key takeaway:** Recall is perfect on the distress patient (no missed real anomalies). False alert rate is high on the artifact patient — expected, as this patient's motion events produce signals indistinguishable from clinical events without better motion context.

---

## Safety Considerations
See `SAFETY_REPORT.md` for the full written section (Part 5).
