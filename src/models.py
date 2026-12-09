"""Los 3 modelos: baseline, improved (class_weight) y final (improved + umbral óptimo)."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .features import build_baseline_preprocessor, build_onehot_preprocessor

SEED = 42


def build_baseline() -> Pipeline:
    return Pipeline([
        ("prep", build_baseline_preprocessor()),
        ("clf", LogisticRegression(random_state=SEED, max_iter=1000)),
    ])


def build_improved() -> Pipeline:
    """One-hot + class_weight='balanced'. El 'final' reutiliza este pipeline con otro umbral."""
    return Pipeline([
        ("prep", build_onehot_preprocessor()),
        ("clf", LogisticRegression(random_state=SEED, max_iter=1000, class_weight="balanced")),
    ])
