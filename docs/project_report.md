# Project Technical Documentation

## AI-Powered Predictive Maintenance System for IoT Devices

---

## 1. Project Summary

This project implements an end-to-end machine learning pipeline for predicting industrial machine failures using IoT sensor data. It uses the AI4I 2020 Predictive Maintenance Dataset from UCI to simulate a real-world industrial environment without requiring physical hardware.

---

## 2. Problem Definition

**Goal:** Given a set of sensor readings from a machine (temperature, rotational speed, torque, tool wear), predict whether the machine will fail.

**Type:** Binary classification (0 = No Failure, 1 = Failure)

**Challenge:** Severe class imbalance — only ~3.4% of records are failures, which is realistic for industrial settings.

---

## 3. Dataset Description

**Source:** AI4I 2020 Predictive Maintenance Dataset — UCI ML Repository  
**Size:** 10,000 records, 14 features  
**Target:** `Machine failure` (binary)

| Feature | Type | Description |
|---|---|---|
| Type | Categorical | Machine quality type: L (low), M (medium), H (high) |
| Air temperature [K] | Continuous | Ambient temperature in Kelvin |
| Process temperature [K] | Continuous | Internal process temperature |
| Rotational speed [rpm] | Continuous | Spindle RPM |
| Torque [Nm] | Continuous | Torque applied |
| Tool wear [min] | Continuous | Cumulative tool usage in minutes |
| Machine failure | Binary | Target: 0 = no failure, 1 = failure |

**Dropped columns:** UDI, Product ID (identifiers), TWF/HDF/PWF/OSF/RNF (failure mode sub-labels — would cause data leakage)

---

## 4. Feature Engineering

| New Feature | Formula | Industrial Meaning |
|---|---|---|
| temp_diff | process_temp − air_temp | Heat buildup inside machine |
| power | torque × (rot_speed × 2π / 60) | Mechanical power (Watts) |
| tool_wear_high | tool_wear > 200 → 1, else 0 | Critical wear threshold flag |
| speed_torque_ratio | rot_speed / (torque + ε) | Mechanical stress indicator |

---

## 5. Model Architecture

### Baseline: Random Forest
- 100 estimators
- class_weight='balanced'
- 5-fold cross-validation

### Final: XGBoost
- 200 estimators, max_depth=5, learning_rate=0.05
- subsample=0.8, colsample_bytree=0.8
- scale_pos_weight = (# negatives) / (# positives) ≈ 29
- 5-fold cross-validation on training set

---

## 6. Evaluation Metrics

| Metric | Why it matters |
|---|---|
| F1-Score (failure class) | Balances precision and recall for the minority class |
| ROC-AUC | Overall discriminability regardless of threshold |
| Confusion Matrix | Shows exact TP/FP/TN/FN breakdown |
| SHAP | Explains which features caused each prediction |

---

## 7. Alert System Logic

```
failure_probability >= 0.70 → HIGH RISK   (immediate maintenance required)
failure_probability >= 0.50 → MODERATE    (schedule maintenance soon)
failure_probability < 0.50  → NORMAL      (no action needed)
```

Output: `outputs/alert_log.csv` — sorted by risk, highest first.

---

## 8. Production Extension Path

In a real industrial deployment, this system would:

1. Connect to MQTT broker receiving live sensor streams
2. Run inference at the edge (on Raspberry Pi / Jetson Nano)
3. Push alerts to a cloud dashboard (AWS IoT / Azure IoT Hub)
4. Integrate with CMMS (Computerized Maintenance Management System)
5. Retrain periodically as new failure patterns emerge

---

## 9. File Reference

| File | Purpose |
|---|---|
| `src/download_dataset.py` | Download UCI dataset |
| `src/preprocess.py` | Clean and encode raw data |
| `src/features.py` | Domain feature engineering |
| `src/train.py` | Train XGBoost + baseline RF |
| `src/evaluate.py` | Metrics, confusion matrix, ROC, SHAP |
| `src/predict.py` | Inference + alert generation |
| `src/visualize.py` | EDA and timeline plots |
| `main.py` | Full pipeline runner |

---

## 10. References

1. Matzka, S. (2020). Explainable Artificial Intelligence for Predictive Maintenance Applications. IEEE.
2. UCI ML Repository — AI4I 2020 Dataset
3. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions (SHAP). NeurIPS.
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD.
