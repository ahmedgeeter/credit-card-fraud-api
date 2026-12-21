"""Paths and dataset facts shared by training and serving."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Time only orders the rows for the split. It counts seconds since the first
# transaction in the file, so its values mean nothing for a new transaction.
FEATURES = [*(f"V{i}" for i in range(1, 29)), "Amount"]
TARGET = "Class"
SEED = 42
