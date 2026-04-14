# src/train.py
# PURPOSE: Train baseline (Random Forest) and final (XGBoost) models
# Saves model and feature names for later inference

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
import joblib
import os


def train_model(df: pd.DataFrame):
    """
    Train an XGBoost classifier to predict machine failure.

    Process:
        1. Split features and target
        2. Train/test split (80/20, stratified)
        3. Baseline Random Forest with 5-fold CV
        4. Final XGBoost with class imbalance handling
        5. Save model and feature list

    Args:
        df: Fully preprocessed and feature-engineered DataFrame

    Returns:
        Tuple of (model, X_test, y_test, feature_names)
    """
    print("[INFO] Starting model training pipeline...")
    print("=" * 50)

    # ── Separate Features and Target ──────────────────────────────────────────
    X = df.drop(columns=['target'])
    y = df['target']

    feature_names = list(X.columns)
    print(f"[INFO] Feature count: {len(feature_names)}")
    print(f"[INFO] Features: {feature_names}")
    print(f"[INFO] Target distribution:\n{y.value_counts().to_string()}")
    print(f"[INFO] Class imbalance ratio: {(y==0).sum() / (y==1).sum():.1f}:1\n")

    # ── Train-Test Split (Stratified to preserve failure ratio) ───────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y          # ensures failure ratio is same in train & test
    )
    print(f"[INFO] Training samples: {len(X_train)}")
    print(f"[INFO] Test samples:     {len(X_test)}\n")

    # ── Baseline Model: Random Forest ─────────────────────────────────────────
    print("[INFO] Training baseline: Random Forest Classifier...")
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,          # use all CPU cores
        class_weight='balanced'
    )
    rf.fit(X_train, y_train)
    rf_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring='f1')
    print(f"[INFO] Random Forest — CV F1: {rf_scores.mean():.4f} ± {rf_scores.std():.4f}")

    # ── Final Model: XGBoost ──────────────────────────────────────────────────
    print("\n[INFO] Training final model: XGBoost Classifier...")

    # scale_pos_weight handles class imbalance (ratio of negatives to positives)
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"[INFO] scale_pos_weight (imbalance correction): {scale_pos_weight:.2f}")

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss',
        verbosity=0
    )
    xgb.fit(X_train, y_train)

    # 5-fold cross-validation
    xgb_scores = cross_val_score(xgb, X_train, y_train, cv=5, scoring='f1')
    print(f"[INFO] XGBoost — CV F1: {xgb_scores.mean():.4f} ± {xgb_scores.std():.4f}")

    # ── Final Evaluation on Test Set ──────────────────────────────────────────
    y_pred = xgb.predict(X_test)
    print("\n[INFO] Classification Report on Held-Out Test Set:")
    print("-" * 50)
    print(classification_report(y_test, y_pred, target_names=['No Failure', 'Failure']))

    # ── Save Model and Metadata ───────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    joblib.dump(xgb, "models/xgb_predictive_model.pkl")
    joblib.dump(feature_names, "models/feature_names.pkl")
    print("[INFO] Model saved  → models/xgb_predictive_model.pkl")
    print("[INFO] Features saved → models/feature_names.pkl\n")

    return xgb, X_test, y_test, feature_names
