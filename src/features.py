# src/features.py
# PURPOSE: Create domain-specific features from raw sensor readings
# These features mimic what industrial engineers compute from sensor data

import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add meaningful engineered features to improve model accuracy.

    Industrial domain knowledge applied:
    - Temperature differential signals heat buildup (failure precursor)
    - Mechanical power = Torque × Angular velocity
    - Tool wear threshold flags maintenance risk
    - Speed-torque ratio detects mechanical stress anomalies

    Args:
        df: Preprocessed DataFrame with raw sensor columns

    Returns:
        DataFrame with additional engineered feature columns
    """
    print("[INFO] Engineering features...")

    # ── Feature 1: Temperature Differential ──────────────────────────────────
    # A rising gap between process temperature and air temperature signals
    # heat buildup inside the machine — a known failure precursor.
    df['temp_diff'] = df['process_temp'] - df['air_temp']

    # ── Feature 2: Mechanical Power Output ───────────────────────────────────
    # Power (W) = Torque (Nm) × Angular velocity (rad/s)
    # Angular velocity: ω = RPM × 2π / 60
    # Abnormal power consumption indicates mechanical inefficiency.
    df['power'] = df['torque'] * (df['rot_speed'] * 2 * np.pi / 60)

    # ── Feature 3: Tool Wear Risk Flag ───────────────────────────────────────
    # Tool wear > 200 minutes is a critical threshold in CNC machining.
    # Beyond this, material fatigue accelerates exponentially.
    df['tool_wear_high'] = (df['tool_wear'] > 200).astype(int)

    # ── Feature 4: Speed-Torque Ratio ────────────────────────────────────────
    # Abnormal ratio between RPM and torque indicates mechanical stress.
    # A small constant (1e-5) prevents division by zero.
    df['speed_torque_ratio'] = df['rot_speed'] / (df['torque'] + 1e-5)

    print(f"[INFO] New features added: temp_diff, power, tool_wear_high, speed_torque_ratio")
    print(f"[INFO] Final dataset shape: {df.shape}")
    print(f"[INFO] Feature columns: {list(df.columns)}\n")

    return df
