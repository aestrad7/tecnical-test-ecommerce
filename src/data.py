"""Carga de datos."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TARGET = "is_return"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA_DIR / "ecommerce_returns_train.csv")
    test = pd.read_csv(DATA_DIR / "ecommerce_returns_test.csv")
    return train, test
