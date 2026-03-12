# Part 5 – Safety-Critical Thinking

**Gray Mobility | Smart Ambulance AI/ML Intern Assignment**
**Author:** Candidate Submission

---

## 1. Most Dangerous Failure Mode

The single most dangerous failure mode is a **silent false negative during rapid
deterioration** — specifically, the system failing to alert when a patient's
condition is worsening quickly but the signals are ambiguous.

### Why it is the most dangerous

In a conventional alarm system, a missed alert is noticeable only in retrospect.
In an ambulance, the paramedic is often occupied with physical interventions
(IV lines, airway management, CPR) and cannot continuously watch a monitor.
The AI system is therefore functioning as the *primary watchdog*, not a
secondary one. If it silently misses a deterioration event — for example, a
patient slipping into cardiogenic shock while the model rates the situation
NORMAL because motion artifacts have suppressed the score — the paramedic
receives no warning and may not notice until it is too late to intervene.

### Conditions that make this likely

- High-motion phase (vehicle on rough road) causes artifact suppression to
  lower the risk score at the exact moment when clinical signs worsen.
- Gradual onset: SpO₂ declining from 97 → 91 over 8 minutes stays within
  the Isolation Forest's "normal" envelope because each 30-second window
  looks only slightly different from the last.
- Sensor disconnection + interpolation: a loose probe produces NaN values
  that are filled with the last good reading (e.g., SpO₂ = 96) while the
  real value may be 82.

### Mitigation already in place

- Separate `sensor_disconnection` alert path independent of clinical score.
- Motion suppression reduces score but does not set it to zero — a genuinely
  critical vital value (SpO₂ < 85) overrides suppression.
- Recall is prioritised over precision in the Isolation Forest contamination
  parameter (set to 0.08, biased toward catching anomalies).

---

## 2. Reducing False Alerts Without Missing Deterioration

False alerts erode paramedic trust ("alarm fatigue"), causing real alerts to be
ignored. The following layered strategy balances sensitivity and specificity:

### a) Tiered alert levels (already implemented)
Rather than a binary ALERT / NO-ALERT, the system uses WATCH → WARNING → CRITICAL.
Paramedics are not interrupted for WATCH; only WARNING and above trigger an
audible/visual notification. This reduces interruptions without suppressing
detection.

### b) Confirmation window
A WARNING requires the risk score to stay ≥ 4.5 for **at least 15 consecutive
seconds** before escalating to an audible alert. Transient spikes (motion bumps)
rarely sustain a high score for that duration. True deterioration does.

### c) Contextual suppression, not blanket suppression
Motion artifact suppression halves the risk score but never eliminates it.
A threshold breach that is severe enough (e.g., SpO₂ < 88 regardless of motion)
bypasses suppression entirely and always alerts.

### d) Trend-based secondary trigger
Independent of the ML model, a purely rule-based trend alarm activates if:
- SpO₂ drops > 3% over any rolling 5-minute window, **or**
- Heart rate increases > 25 bpm over any rolling 3-minute window

This ensures slow-onset deterioration is not missed even if the Isolation Forest
(trained on short-window features) rates individual windows as normal.

### e) Continuous model recalibration
After each transport, paramedic outcome annotations (if available) are used to
retrain the Isolation Forest's contamination parameter and feature weights.
Patients where the model over-alerted reduce the threshold; patients where it
under-alerted raise it.

---

## 3. What Should Never Be Fully Automated in Medical AI Systems

Several decision classes must always retain a **human in the loop**, regardless
of how accurate the AI becomes:

### a) Treatment decisions
The AI system should *alert*, never *act*. It must not autonomously administer
medication, adjust an IV drip rate, or apply a defibrillator. These actions
require clinical judgment that integrates information the sensor stream cannot
capture (patient history, allergies, mechanism of injury, paramedic's
physical examination findings).

### b) Triage override in multi-patient scenarios
When multiple patients are present (mass casualty), ranking decisions — who
receives limited resources first — must remain with the senior paramedic. The AI
can present risk scores for each patient, but the final allocation decision
involves ethical and contextual factors no model should make autonomously.

### c) Alert suppression / silencing
A paramedic must be able to silence an alert, but the system must log this
action with a timestamp and require explicit confirmation ("I have assessed the
patient and this alert is a false positive"). Full automatic suppression without
human acknowledgment is never acceptable in a safety-critical path.

### d) Diagnosis
The system generates *risk signals*, not diagnoses. It should never display
labels like "Patient has myocardial infarction" on the interface. Such labels
can anchor the paramedic's thinking and cause them to miss an alternative
diagnosis. The output must remain probabilistic and non-diagnostic:
"Deteriorating — urgent review needed."

### e) Communication to receiving hospital
The AI may *draft* a pre-alert message to the emergency department based on
risk scores and vital trends, but a human (paramedic or dispatcher) must
review and transmit it. Automated clinical communication without human
verification has caused patient harm in documented real-world incidents.

---

*This document addresses Part 5 of the Gray Mobility AI/ML Engineer Intern
Assignment. For code, methodology, and evaluation metrics refer to the
accompanying repository.*
