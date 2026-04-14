#!/usr/bin/env python3
# main.py
# ─────────────────────────────────────────────────────────────────────────────
#  AI-Powered Predictive Maintenance System for IoT Devices
#  Author  : [Your Name]
#  Dataset : AI4I 2020 Predictive Maintenance — UCI ML Repository
#  Stack   : Python · Pandas · Scikit-learn · XGBoost · SHAP · Matplotlib
# ─────────────────────────────────────────────────────────────────────────────
#
#  USAGE:
#      Step 1 — Download dataset:  python src/download_dataset.py
#      Step 2 — Run pipeline:      python main.py
#
#  OUTPUTS (saved to outputs/):
#      confusion_matrix.png     — model accuracy breakdown
#      roc_curve.png            — ROC-AUC performance curve
#      shap_summary.png         — feature importance (explainable AI)
#      failure_distribution.png — probability distribution by class
#      sensor_trends.png        — sensor readings over time
#      failure_timeline.png     — failure predictions over time
#      alert_log.csv            — list of high-risk machine records
#      full_predictions.csv     — complete prediction results
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys

# ── Import pipeline modules ───────────────────────────────────────────────────
from src.preprocess       import load_and_preprocess, normalize_features
from src.features         import engineer_features
from src.train            import train_model
from src.evaluate         import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_feature_importance,
    plot_failure_distribution,
    plot_sensor_trends,
)
from src.predict          import predict_and_alert
from src.visualize        import run_full_eda, plot_failure_timeline

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_PATH   = "data/raw/ai4i2020.csv"
MODEL_PATH  = "models/xgb_predictive_model.pkl"


def check_dataset():
    """Verify dataset exists before running pipeline."""
    if not os.path.exists(DATA_PATH):
        print(f"[ERROR] Dataset not found at: {DATA_PATH}")
        print("[INFO]  Run this first:  python src/download_dataset.py")
        sys.exit(1)
    print(f"[INFO] Dataset found at: {DATA_PATH}")


def main():
    print()
    print("=" * 62)
    print("   AI-POWERED PREDICTIVE MAINTENANCE SYSTEM FOR IOT DEVICES")
    print("=" * 62)
    print()

    # ── Step 0: Verify dataset exists ─────────────────────────────────────────
    check_dataset()

    # ── Step 1: Load & Preprocess ─────────────────────────────────────────────
    print("─" * 40)
    print("  PHASE 1 — DATA LOADING & PREPROCESSING")
    print("─" * 40)
    df = load_and_preprocess(DATA_PATH)

    # ── Step 2: Feature Engineering ───────────────────────────────────────────
    print("─" * 40)
    print("  PHASE 2 — FEATURE ENGINEERING")
    print("─" * 40)
    df = engineer_features(df)

    # ── Step 3: EDA Visualizations ────────────────────────────────────────────
    print("─" * 40)
    print("  PHASE 3 — EXPLORATORY DATA ANALYSIS")
    print("─" * 40)
    run_full_eda(df)

    # ── Step 4: Normalize Features ────────────────────────────────────────────
    print("─" * 40)
    print("  PHASE 4 — NORMALIZATION")
    print("─" * 40)
    df, scaler = normalize_features(df)

    # Save processed dataset
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/cleaned_data.csv", index=False)
    print("[INFO] Processed data saved → data/processed/cleaned_data.csv\n")

    # ── Step 5: Sensor Trend Visualization (before training) ──────────────────
    print("─" * 40)
    print("  PHASE 5 — SENSOR TREND VISUALIZATION")
    print("─" * 40)
    plot_sensor_trends(df)

    # ── Step 6: Model Training ────────────────────────────────────────────────
    print("─" * 40)
    print("  PHASE 6 — MODEL TRAINING")
    print("─" * 40)
    model, X_test, y_test, feature_names = train_model(df)

    # ── Step 7: Model Evaluation ──────────────────────────────────────────────
    print("─" * 40)
    print("  PHASE 7 — MODEL EVALUATION & VISUALIZATION")
    print("─" * 40)
    plot_confusion_matrix(model, X_test, y_test)
    plot_roc_curve(model, X_test, y_test)
    plot_feature_importance(model, feature_names, X_test)
    plot_failure_distribution(model, X_test, y_test)

    # ── Step 8: Failure Prediction & Alerts ───────────────────────────────────
    print("─" * 40)
    print("  PHASE 8 — FAILURE PREDICTION & ALERT GENERATION")
    print("─" * 40)
    result_df = predict_and_alert(df, model_path=MODEL_PATH)

    # ── Step 9: Failure Timeline ──────────────────────────────────────────────
    print("─" * 40)
    print("  PHASE 9 — FAILURE PREDICTION TIMELINE")
    print("─" * 40)
    plot_failure_timeline(result_df)

    # ── Done ──────────────────────────────────────────────────────────────────
    print()
    print("=" * 62)
    print("  PIPELINE COMPLETE — ALL OUTPUTS SAVED TO outputs/")
    print("=" * 62)
    print()
    print("  Generated files:")
    outputs = [
        "outputs/confusion_matrix.png",
        "outputs/roc_curve.png",
        "outputs/shap_summary.png",
        "outputs/failure_distribution.png",
        "outputs/sensor_trends.png",
        "outputs/class_distribution.png",
        "outputs/sensor_boxplots.png",
        "outputs/correlation_heatmap.png",
        "outputs/failure_timeline.png",
        "outputs/alert_log.csv",
        "outputs/full_predictions.csv",
    ]
    for f in outputs:
        status = "✓" if os.path.exists(f) else "✗"
        print(f"    {status}  {f}")
    print()
    print("  Next steps:")
    print("    1. Copy outputs/ screenshots to images/ for README")
    print("    2. git add . && git commit -m 'feat: add model outputs'")
    print("    3. git push origin main")
    print()


if __name__ == "__main__":
    main()
