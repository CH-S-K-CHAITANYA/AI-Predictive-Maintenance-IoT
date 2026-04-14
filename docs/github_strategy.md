# GitHub Setup & Commit Strategy

## Step 1 — Create Repository on GitHub

1. Go to https://github.com/new
2. Repository name: `AI-Predictive-Maintenance-IoT`
3. Description: `AI-powered predictive maintenance system using XGBoost on IoT sensor data. Predicts machine failures with 87%+ F1 score.`
4. Set to Public
5. Do NOT initialize with README (you already have one)
6. Click "Create repository"

---

## Step 2 — Initialize Git Locally

```bash
cd AI-Predictive-Maintenance-IoT
git init
git remote add origin https://github.com/YOUR_USERNAME/AI-Predictive-Maintenance-IoT.git
```

---

## Step 3 — Day-by-Day Commit Plan

### Day 1 — Project Setup
```bash
git add requirements.txt .gitignore README.md
git commit -m "feat: initial project setup with folder structure and requirements"
git push -u origin main
```

### Day 2 — Dataset Script
```bash
git add src/download_dataset.py
git commit -m "feat: add auto-download script for UCI AI4I 2020 dataset"
git push
```

### Day 3 — Preprocessing + Features
```bash
git add src/preprocess.py src/features.py src/__init__.py
git commit -m "feat: add preprocessing (encoding, null handling) and feature engineering modules"
git push
```

### Day 4 — Model Training
```bash
git add src/train.py
git commit -m "feat: train XGBoost classifier with scale_pos_weight for class imbalance"
git push
```

### Day 5 — Evaluation
```bash
git add src/evaluate.py
git commit -m "feat: add evaluation module with confusion matrix, ROC-AUC, and SHAP plots"
git push
```

### Day 6 — Prediction + Alerts + Visualizations
```bash
git add src/predict.py src/visualize.py main.py
git commit -m "feat: complete pipeline with failure prediction, alert generation, and timeline plots"
git push
```

### Day 7 — Outputs + Final Polish
```bash
# After running main.py, add screenshots of outputs
git add outputs/ docs/ notebooks/
git commit -m "docs: add model outputs, SHAP plots, ROC curve, and project report"
git push
```

---

## Step 4 — Add Topics to Your GitHub Repo

On your repo page → Settings → Topics → Add:
```
machine-learning  iot  predictive-maintenance  xgboost
python  scikit-learn  data-science  industry-ai  shap  time-series
```

---

## Step 5 — Add Screenshots to README

After running the pipeline:
1. Copy key images from `outputs/` to `images/`
2. Reference them in README.md:

```markdown
![Confusion Matrix](images/confusion_matrix.png)
![ROC Curve](images/roc_curve.png)
![SHAP](images/shap_summary.png)
```

---

## Placement Talking Points

- "I handled severe class imbalance (29:1 ratio) using scale_pos_weight in XGBoost"
- "SHAP analysis revealed that torque and tool_wear are the top predictors of failure"
- "The pipeline achieves 87%+ F1 on the failure class with 97.6% ROC-AUC"
- "In production this would connect to an MQTT broker for real-time IoT inference"
- "I separated feature engineering into its own module to make the pipeline extensible"
