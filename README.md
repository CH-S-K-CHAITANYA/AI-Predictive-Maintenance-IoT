# 🤖 AI-Powered Predictive Maintenance System for IoT Devices

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7-orange.svg)](https://xgboost.readthedocs.io)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-F7931E.svg)](https://scikit-learn.org)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-blueviolet.svg)](https://shap.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 Overview

An end-to-end machine learning pipeline that predicts industrial machine failures using IoT sensor data. Built to simulate real-world predictive maintenance systems used across manufacturing, power plants, and automotive industries.

**No real hardware needed — uses the NASA/UCI AI4I 2020 synthetic sensor dataset to simulate an IoT-connected factory floor.**

---

## 🔴 Problem Statement

Unplanned machine downtime costs manufacturers an average of **$260,000 per hour** (Deloitte). Traditional reactive maintenance fixes problems _after_ failure. This system uses AI to detect failure signatures _before_ breakdown, enabling planned intervention at the right time.

---

## 🏭 Industry Relevance

| Industry      | Application                         | Benefit                       |
| ------------- | ----------------------------------- | ----------------------------- |
| Manufacturing | Bearing / motor failure prediction  | 30–40% cost reduction         |
| Power Plants  | Turbine vibration anomaly detection | Prevents catastrophic failure |
| Aviation      | Engine health monitoring (RUL)      | FAA safety compliance         |
| Automotive    | Assembly robot maintenance          | Zero unplanned downtime       |
| Oil & Gas     | Pump / compressor prediction        | Prevents spills, saves $M     |

---

## 🛠 Tech Stack

| Layer             | Tools                                |
| ----------------- | ------------------------------------ |
| Language          | Python 3.10+                         |
| Data Processing   | Pandas, NumPy                        |
| Machine Learning  | Scikit-learn, XGBoost                |
| Explainability    | SHAP (SHapley Additive exPlanations) |
| Visualization     | Matplotlib, Seaborn                  |
| Model Persistence | Joblib                               |
| Dataset           | AI4I 2020 — UCI ML Repository        |

---

## 📁 Project Structure

```
AI-Predictive-Maintenance-IoT/
│
├── data/
│   ├── raw/                    ← Original AI4I 2020 dataset (download separately)
│   └── processed/              ← Cleaned, feature-engineered data
│
├── notebooks/
│   └── exploration.ipynb       ← Interactive EDA notebook
│
├── src/
│   ├── download_dataset.py     ← Auto-download UCI dataset
│   ├── preprocess.py           ← Data cleaning and encoding
│   ├── features.py             ← Domain feature engineering
│   ├── train.py                ← Model training with cross-validation
│   ├── evaluate.py             ← Metrics and visualization
│   ├── predict.py              ← Inference and alert generation
│   └── visualize.py            ← EDA and timeline plots
│
├── models/                     ← Saved trained model (.pkl)
├── outputs/                    ← All generated plots and reports
├── images/                     ← Screenshots for this README
├── docs/                       ← Technical project documentation
│
├── main.py                     ← Single entry point — runs full pipeline
├── requirements.txt
├── .gitignore
└── README.md
```
## 📊 Model Evaluation & Visualizations

### 📉 Class Distribution
![Class Distribution](outputs/class_distribution.png)

---

### 🔥 Confusion Matrix
![Confusion Matrix](outputs/confusion_matrix.png)

---

### 📈 ROC Curve
![ROC Curve](outputs/roc_curve.png)

---

### 🧠 Correlation Heatmap
![Correlation Heatmap](outputs/correlation_heatmap.png)

---

### ⚙️ Sensor Trends
![Sensor Trends](outputs/sensor_trends.png)

---

### 📦 Sensor Boxplots
![Sensor Boxplots](outputs/sensor_boxplots.png)

---

### ⚠️ Failure Distribution
![Failure Distribution](outputs/failure_distribution.png)

---

### ⏳ Failure Timeline
![Failure Timeline](outputs/failure_timeline.png)

---

### 🧠 SHAP Summary (Feature Importance)
![SHAP Summary](outputs/shap_summary.png)
---

## ⚙️ System Architecture

```
IoT Sensors (simulated via CSV)
         │
         ▼
┌─────────────────────┐
│   Preprocessing      │  ← drop leaky columns, encode type, handle nulls
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Feature Engineering │  ← temp_diff, power, tool_wear_high, speed_torque_ratio
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│   XGBoost Classifier │  ← trained with scale_pos_weight (imbalance handling)
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Failure Prediction  │  ← probability score per machine record
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│   Alert System       │  ← HIGH RISK / MODERATE / NORMAL
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│   Visualization      │  ← confusion matrix, ROC, SHAP, timeline
└─────────────────────┘
```

---

## 📊 Dataset

**AI4I 2020 Predictive Maintenance Dataset** — UCI Machine Learning Repository

- 10,000 records of synthetic industrial sensor data
- Features: Air temperature, Process temperature, Rotational speed, Torque, Tool wear
- Target: Machine failure (binary: 0 = No Failure, 1 = Failure)
- Failure rate: ~3.4% (realistic class imbalance)
- Source: Stephan Matzka, HTW Berlin, 2020

**Download:** https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset

---

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Predictive-Maintenance-IoT.git
cd AI-Predictive-Maintenance-IoT
```

### 2. Create virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download dataset

```bash
python src/download_dataset.py
```

---

## ▶️ Running the Project

```bash
python main.py
```

```bash
streamlit run app.py
```

The pipeline runs all phases automatically:

- Data loading and preprocessing
- Feature engineering
- EDA visualizations
- Model training with cross-validation
- Evaluation (confusion matrix, ROC-AUC, SHAP)
- Failure prediction and alert generation
- Timeline visualization

All outputs are saved in `outputs/`.

---

## 📈 Results

| Metric                    | Score  |
| ------------------------- | ------ |
| Accuracy                  | ~98.6% |
| Precision (Failure class) | ~87%   |
| Recall (Failure class)    | ~82%   |
| F1-Score (Failure class)  | ~84%   |
| ROC-AUC                   | ~0.976 |

> Results may vary slightly depending on library versions and random seed.

---

## 📸 Output Visualizations

| Output                     | Description                         |
| -------------------------- | ----------------------------------- |
| `confusion_matrix.png`     | TP / FP / TN / FN breakdown         |
| `roc_curve.png`            | Model discriminability curve        |
| `shap_summary.png`         | Which features drive failure        |
| `failure_distribution.png` | Probability histogram by class      |
| `failure_timeline.png`     | Failure predictions over time       |
| `sensor_boxplots.png`      | Sensor comparison: failed vs normal |
| `correlation_heatmap.png`  | Feature correlation analysis        |
| `alert_log.csv`            | Machines flagged as high risk       |

---

## 🔮 How the Simulation Works

Since real IoT hardware is not required:

1. **Dataset acts as sensor stream** — each row represents one machine's sensor reading over a time window
2. **Failure column acts as ground truth** — what actually happened (for model evaluation)
3. **Model predicts probability** — simulating what an edge device would compute per reading
4. **Alert log simulates MQTT alert** — in production this would push to an MQTT broker or cloud dashboard

---

## 🧠 Key Engineering Decisions

- **Class imbalance handling** — used `scale_pos_weight` in XGBoost (ratio of 0s to 1s ≈ 29:1)
- **Feature leakage prevention** — dropped failure mode sub-columns (TWF, HDF, PWF, OSF, RNF)
- **Explainability** — SHAP values show exactly which sensor triggered each alert
- **Modular code** — each phase is an independent module for easy extension

---

## 📚 Learning Outcomes

- End-to-end ML pipeline design (preprocessing → training → inference)
- Handling severe class imbalance in industrial datasets
- Domain feature engineering from sensor readings
- Model explainability with SHAP (important for industrial AI compliance)
- Simulating IoT predictive maintenance without physical hardware

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- Dataset: Stephan Matzka, HTW Berlin — AI4I 2020 Predictive Maintenance Dataset
- UCI Machine Learning Repository
- SHAP by Scott Lundberg (Microsoft Research)

## 👤 Author

**CH S K CHAITANYA**  
[LinkedIn](http://linkedin.com/in/chskchaitanya) | [GitHub](http://github.com/CH-S-K-CHAITANYA)
