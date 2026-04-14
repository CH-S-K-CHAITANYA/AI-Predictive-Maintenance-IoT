# src/download_dataset.py
# PURPOSE: Auto-download the AI4I 2020 Predictive Maintenance Dataset from UCI
# Run this script FIRST before running main.py

import os
import sys
import requests

# ── Dataset source ────────────────────────────────────────────────────────────
DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases"
    "/00601/ai4i2020.csv"
)
SAVE_PATH = "data/raw/ai4i2020.csv"


def download_dataset():
    """
    Download AI4I 2020 dataset from UCI ML Repository.

    Dataset info:
        - 10,000 records of synthetic industrial sensor data
        - 14 features including temperature, speed, torque, tool wear
        - Binary failure label + 5 failure mode sub-labels
        - Published by Stephan Matzka, 2020
        - URL: https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset
    """
    os.makedirs("data/raw", exist_ok=True)

    # Skip download if file already exists
    if os.path.exists(SAVE_PATH):
        size_kb = os.path.getsize(SAVE_PATH) / 1024
        print(f"[INFO] Dataset already exists at '{SAVE_PATH}' ({size_kb:.1f} KB)")
        print("[INFO] Delete the file and re-run to force a fresh download.")
        return True

    print("[INFO] Downloading AI4I 2020 Predictive Maintenance Dataset...")
    print(f"[INFO] Source: {DATASET_URL}")
    print("[INFO] Please wait...\n")

    try:
        response = requests.get(DATASET_URL, timeout=60, stream=True)
        response.raise_for_status()

        with open(SAVE_PATH, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        size_kb = os.path.getsize(SAVE_PATH) / 1024
        print(f"[SUCCESS] Dataset downloaded successfully!")
        print(f"[INFO] Saved to: {SAVE_PATH}")
        print(f"[INFO] File size: {size_kb:.1f} KB\n")
        return True

    except requests.exceptions.ConnectionError:
        print("[ERROR] No internet connection or URL unreachable.")
        _print_manual_instructions()
        return False

    except requests.exceptions.HTTPError as e:
        print(f"[ERROR] HTTP error: {e}")
        _print_manual_instructions()
        return False

    except Exception as e:
        print(f"[ERROR] Unexpected error: {e}")
        _print_manual_instructions()
        return False


def _print_manual_instructions():
    """Print fallback instructions for manual download."""
    print("\n" + "=" * 60)
    print("  MANUAL DOWNLOAD INSTRUCTIONS")
    print("=" * 60)
    print("  1. Visit: https://archive.ics.uci.edu/ml/datasets/")
    print("            AI4I+2020+Predictive+Maintenance+Dataset")
    print("  2. Download the file: ai4i2020.csv")
    print("  3. Place it in:       data/raw/ai4i2020.csv")
    print("  4. Then run:          python main.py")
    print("=" * 60)


if __name__ == "__main__":
    success = download_dataset()
    sys.exit(0 if success else 1)
