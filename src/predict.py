# src/predict.py
# PURPOSE: Load saved model, predict failure probability, generate alert log
# This module simulates what an edge IoT inference engine would do in production

import pandas as pd
import numpy as np
import joblib
import os


def predict_and_alert(
    df: pd.DataFrame,
    model_path: str = "models/xgb_predictive_model.pkl",
    threshold: float = 0.5
) -> pd.DataFrame:
    """
    Load saved XGBoost model and run failure prediction on the full dataset.

    Alert levels:
        🔴 HIGH RISK   — failure probability >= 70%  (immediate action required)
        🟡 MODERATE    — failure probability >= 50%  (schedule maintenance soon)
        🟢 NORMAL      — failure probability <  50%  (no action needed)

    Args:
        df:         Full preprocessed + feature-engineered DataFrame
        model_path: Path to saved .pkl model file
        threshold:  Probability threshold for classifying as failure (default 0.5)

    Returns:
        DataFrame with failure_probability, predicted_failure, and alert columns
    """
    print("[INFO] Loading saved model for prediction...")
    model = joblib.load(model_path)
    feature_names = joblib.load("models/feature_names.pkl")

    # Select only the features the model was trained on
    X = df[feature_names]

    # ── Run Inference ─────────────────────────────────────────────────────────
    probs = model.predict_proba(X)[:, 1]       # probability of failure
    preds = (probs >= threshold).astype(int)   # binary prediction

    # ── Attach results to DataFrame ───────────────────────────────────────────
    result_df = df.copy()
    result_df['failure_probability'] = np.round(probs, 4)
    result_df['predicted_failure']   = preds
    result_df['alert_level'] = result_df['failure_probability'].apply(
        lambda p: 'HIGH_RISK' if p >= 0.70
                  else ('MODERATE' if p >= 0.50 else 'NORMAL')
    )
    result_df['alert_emoji'] = result_df['failure_probability'].apply(
        lambda p: 'CRITICAL' if p >= 0.70
                  else ('WARNING' if p >= 0.50 else 'OK')
    )

    # ── Save Alert Log ────────────────────────────────────────────────────────
    os.makedirs("outputs", exist_ok=True)

    # Full results
    result_df.to_csv("outputs/full_predictions.csv", index=False)

    # Alert log: only machines flagged as failure
    alert_df = result_df[result_df['predicted_failure'] == 1].copy()
    alert_df = alert_df.sort_values('failure_probability', ascending=False)
    alert_df.to_csv("outputs/alert_log.csv", index=False)

    # ── Print Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  PREDICTIVE MAINTENANCE — ALERT SUMMARY")
    print("=" * 55)
    print(f"  Total records analyzed    : {len(result_df):,}")
    print(f"  Predicted failures        : {preds.sum():,}")
    print(f"  Predicted failure rate    : {preds.mean():.2%}")
    print(f"  HIGH RISK alerts (>=70%)  : {(probs >= 0.70).sum():,}")
    print(f"  MODERATE alerts (50-70%)  : {((probs >= 0.50) & (probs < 0.70)).sum():,}")
    print(f"  Normal (healthy machines) : {(probs < 0.50).sum():,}")
    print("=" * 55)
    print(f"\n  Alert log saved → outputs/alert_log.csv")
    print(f"  Full results   → outputs/full_predictions.csv\n")

    # ── Top 10 Highest Risk Records ───────────────────────────────────────────
    display_cols = ['air_temp', 'process_temp', 'torque',
                    'tool_wear', 'failure_probability', 'alert_level']
    display_cols = [c for c in display_cols if c in result_df.columns]

    top_risk = result_df.nlargest(10, 'failure_probability')[display_cols]
    print("[INFO] Top 10 Highest Risk Machine Records:")
    print("-" * 55)
    print(top_risk.to_string(index=False))
    print()

    return result_df


def predict_single_record(record: dict,
                           model_path: str = "models/xgb_predictive_model.pkl") -> dict:
    """
    Predict failure for a single machine record (simulates real-time IoT inference).

    Args:
        record: Dict of sensor readings, e.g.:
                {'Type': 1, 'air_temp': 298.5, 'process_temp': 309.1,
                 'rot_speed': 1500, 'torque': 42.0, 'tool_wear': 180,
                 'temp_diff': 10.6, 'power': 6597.3,
                 'tool_wear_high': 0, 'speed_torque_ratio': 35.7}
        model_path: Path to saved model

    Returns:
        Dict with failure_probability and alert_level
    """
    model = joblib.load(model_path)
    feature_names = joblib.load("models/feature_names.pkl")

    input_df = pd.DataFrame([record])[feature_names]
    prob = model.predict_proba(input_df)[0, 1]

    result = {
        'failure_probability': round(float(prob), 4),
        'predicted_failure': int(prob >= 0.5),
        'alert_level': 'HIGH_RISK' if prob >= 0.7 else ('MODERATE' if prob >= 0.5 else 'NORMAL')
    }

    print(f"\n[INFERENCE] Single Record Prediction:")
    print(f"  Failure Probability : {result['failure_probability']:.2%}")
    print(f"  Alert Level         : {result['alert_level']}")

    return result
