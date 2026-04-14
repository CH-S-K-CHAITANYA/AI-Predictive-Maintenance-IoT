# src/preprocess.py
# PURPOSE: Load and clean the raw AI4I 2020 Predictive Maintenance dataset

import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os


def load_and_preprocess(filepath: str) -> pd.DataFrame:
    """
    Load the AI4I 2020 dataset and preprocess it.
    Returns a clean DataFrame ready for feature engineering.
    """
    print("[INFO] Loading dataset...")
    df = pd.read_csv(filepath)

    print(f"[INFO] Dataset shape: {df.shape}")
    print(f"[INFO] Columns: {list(df.columns)}")

    # Drop non-informative identifier columns
    df = df.drop(columns=['UDI', 'Product ID'], errors='ignore')

    # Encode machine type: L=0, M=1, H=2
    type_map = {'L': 0, 'M': 1, 'H': 2}
    df['Type'] = df['Type'].map(type_map)

    # Rename columns to clean names
    df = df.rename(columns={
        'Machine failure': 'target',
        'Air temperature [K]': 'air_temp',
        'Process temperature [K]': 'process_temp',
        'Rotational speed [rpm]': 'rot_speed',
        'Torque [Nm]': 'torque',
        'Tool wear [min]': 'tool_wear'
    })

    # Drop failure mode sub-columns (they directly leak the target — remove to avoid data leakage)
    failure_mode_cols = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    df = df.drop(columns=failure_mode_cols, errors='ignore')

    # Handle missing values
    missing = df.isnull().sum().sum()
    print(f"[INFO] Missing values found: {missing}")
    df = df.dropna()

    print(f"[INFO] Clean dataset shape: {df.shape}")
    print(f"[INFO] Failure rate in dataset: {df['target'].mean():.2%}")
    print("[INFO] Preprocessing complete.\n")

    return df


def normalize_features(df: pd.DataFrame, scaler_path: str = "models/scaler.pkl"):
    """
    Normalize numerical features using StandardScaler.
    Saves scaler to disk for future inference use.

    Args:
        df: Preprocessed and feature-engineered DataFrame
        scaler_path: Path to save the fitted scaler

    Returns:
        Normalized DataFrame and fitted scaler
    """
    num_cols = ['air_temp', 'process_temp', 'rot_speed', 'torque',
                'tool_wear', 'temp_diff', 'power', 'speed_torque_ratio']

    # Only normalize columns that actually exist in the dataframe
    num_cols = [c for c in num_cols if c in df.columns]

    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, scaler_path)
    print(f"[INFO] Scaler saved to {scaler_path}")

    return df, scaler
