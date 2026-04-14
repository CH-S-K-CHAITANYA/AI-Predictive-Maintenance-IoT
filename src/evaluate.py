# src/evaluate.py
# PURPOSE: Generate all evaluation metrics, plots, and visualizations
# All outputs are saved to the outputs/ folder

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    classification_report
)

os.makedirs("outputs", exist_ok=True)

# ── Consistent plot style ─────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def plot_confusion_matrix(model, X_test, y_test):
    """
    Generate and save a styled confusion matrix.
    Shows True Positives, False Positives, True Negatives, False Negatives.
    """
    print("[INFO] Generating confusion matrix...")

    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(7, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['No Failure', 'Failure']
    )
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title('Confusion Matrix — Predictive Maintenance Model', fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("[INFO] Saved → outputs/confusion_matrix.png\n")


def plot_roc_curve(model, X_test, y_test):
    """
    Generate and save an ROC-AUC curve.
    AUC measures overall model discriminability (1.0 = perfect, 0.5 = random).
    """
    print("[INFO] Generating ROC-AUC curve...")

    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color='steelblue', lw=2.5,
            label=f'XGBoost (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--',
            label='Random Classifier (AUC = 0.500)')
    ax.fill_between(fpr, tpr, alpha=0.08, color='steelblue')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC-AUC Curve — Machine Failure Prediction', fontsize=13)
    ax.legend(fontsize=11, loc='lower right')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    plt.tight_layout()
    plt.savefig("outputs/roc_curve.png", dpi=150, bbox_inches='tight')
    plt.show()
    print(f"[INFO] ROC-AUC Score: {roc_auc:.4f}")
    print("[INFO] Saved → outputs/roc_curve.png\n")


def plot_feature_importance(model, feature_names, X_test):
    """
    Generate SHAP (SHapley Additive exPlanations) summary plot.
    SHAP shows WHICH features drive failure predictions and by how much.
    This is critical for explainable AI in industrial settings.
    """
    print("[INFO] Generating SHAP feature importance plot...")
    print("[INFO] This may take 30-60 seconds for SHAP computation...")

    try:
        import shap
        X_test_df = pd.DataFrame(X_test, columns=feature_names)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_df)

        plt.figure(figsize=(9, 6))
        shap.summary_plot(shap_values, X_test_df, show=False)
        plt.title('SHAP Feature Importance — Drivers of Machine Failure', fontsize=13)
        plt.tight_layout()
        plt.savefig("outputs/shap_summary.png", dpi=150, bbox_inches='tight')
        plt.show()
        print("[INFO] Saved → outputs/shap_summary.png\n")

    except ImportError:
        print("[WARNING] SHAP not installed. Falling back to XGBoost native feature importance.")
        _plot_native_importance(model, feature_names)


def _plot_native_importance(model, feature_names):
    """Fallback: XGBoost native feature importance if SHAP is unavailable."""
    importance = model.feature_importances_
    sorted_idx = np.argsort(importance)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(feature_names)))
    bars = ax.barh(
        [feature_names[i] for i in sorted_idx],
        [importance[i] for i in sorted_idx],
        color=colors
    )
    ax.set_xlabel('Feature Importance Score', fontsize=12)
    ax.set_title('XGBoost Feature Importance', fontsize=13)
    plt.tight_layout()
    plt.savefig("outputs/shap_summary.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("[INFO] Saved → outputs/shap_summary.png\n")


def plot_failure_distribution(model, X_test, y_test):
    """
    Show the distribution of predicted failure probabilities.
    Well-separated distributions = model is confident and accurate.
    Overlapping distributions = model is uncertain.
    """
    print("[INFO] Generating failure probability distribution plot...")

    y_prob = model.predict_proba(X_test)[:, 1]
    df_plot = pd.DataFrame({'prob': y_prob, 'actual': y_test.values})

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(df_plot[df_plot['actual'] == 0]['prob'],
            bins=50, alpha=0.65, color='#2196F3',
            label='No Failure (Actual)', edgecolor='white')
    ax.hist(df_plot[df_plot['actual'] == 1]['prob'],
            bins=50, alpha=0.65, color='#F44336',
            label='Failure (Actual)', edgecolor='white')

    ax.axvline(x=0.5, color='black', linestyle='--', lw=1.8,
               label='Decision Threshold (0.5)')
    ax.set_xlabel('Predicted Failure Probability', fontsize=12)
    ax.set_ylabel('Number of Records', fontsize=12)
    ax.set_title('Failure Probability Distribution by Actual Class', fontsize=13)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig("outputs/failure_distribution.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("[INFO] Saved → outputs/failure_distribution.png\n")


def plot_sensor_trends(df: pd.DataFrame, n_samples: int = 500):
    """
    Plot key sensor readings over time (sample of records).
    Helps visualize what sensor patterns precede failures.
    """
    print("[INFO] Generating sensor trend plots...")

    sample = df.head(n_samples).copy()
    sample['index'] = range(len(sample))

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    # Temperature trend
    axes[0].plot(sample['index'], sample['air_temp'], label='Air Temp', alpha=0.7, lw=1)
    axes[0].plot(sample['index'], sample['process_temp'], label='Process Temp', alpha=0.7, lw=1)
    axes[0].set_ylabel('Temperature (normalized)', fontsize=10)
    axes[0].set_title('Sensor Readings Over Time (First 500 Records)', fontsize=12)
    axes[0].legend(fontsize=9)

    # Torque trend with failure markers
    axes[1].plot(sample['index'], sample['torque'], color='darkorange', alpha=0.7, lw=1)
    failures = sample[sample['target'] == 1]
    axes[1].scatter(failures['index'], failures['torque'],
                    color='red', s=40, zorder=5, label='Failure event', marker='x')
    axes[1].set_ylabel('Torque (normalized)', fontsize=10)
    axes[1].legend(fontsize=9)

    # Tool wear
    axes[2].plot(sample['index'], sample['tool_wear'], color='green', alpha=0.7, lw=1)
    axes[2].set_ylabel('Tool Wear (normalized)', fontsize=10)
    axes[2].set_xlabel('Record Index', fontsize=10)

    plt.tight_layout()
    plt.savefig("outputs/sensor_trends.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("[INFO] Saved → outputs/sensor_trends.png\n")
