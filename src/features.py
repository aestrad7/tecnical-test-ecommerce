"""Features: preprocesadores de los dos esquemas de codificación."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import TARGET

NUMERIC = [
    "customer_age", "customer_tenure_days", "product_price",
    "days_since_last_purchase", "previous_returns", "product_rating",
    "discount_applied",
]
CATEGORICAL = ["product_category", "size_purchased"]


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[NUMERIC + CATEGORICAL], df[TARGET]


def _cat_imputer() -> SimpleImputer:
    # size_purchased es NaN fuera de Fashion: se imputa con la moda (como el original)
    return SimpleImputer(strategy="most_frequent")


def build_baseline_preprocessor() -> Pipeline:
    """Codificación ordinal (LabelEncoder del baseline original) + escalado."""
    cat = Pipeline([
        ("impute", _cat_imputer()),
        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return Pipeline([
        ("columns", ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", cat, CATEGORICAL)])),
        ("scale", StandardScaler()),
    ])


def build_onehot_preprocessor() -> Pipeline:
    """One-hot (drop='first') + escalado, como baseline_improved_model.py."""
    cat = Pipeline([
        ("impute", _cat_imputer()),
        ("encode", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    return Pipeline([
        ("columns", ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", cat, CATEGORICAL)])),
        ("scale", StandardScaler()),
    ])
