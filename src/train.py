"""Pipeline completo: datos -> features -> 3 modelos -> evaluación -> artefactos.

Uso: python -m src.train   (o `make train`)
"""
import json

import joblib
import numpy as np
from sklearn.model_selection import cross_val_predict, StratifiedKFold

from .data import ROOT, load_data
from .evaluate import evaluate, optimal_threshold
from .features import split_xy
from .models import SEED, build_baseline, build_improved

ARTIFACTS = ROOT / "models" / "artifacts"
METRICS_PATH = ROOT / "models" / "outputs" / "metrics.json"


def _round(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def main() -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    train, test = load_data()
    X_tr, y_tr = split_xy(train)
    X_te, y_te = split_xy(test)

    baseline = build_baseline().fit(X_tr, y_tr)
    improved = build_improved().fit(X_tr, y_tr)

    # Umbral del modelo final: se elige con predicciones out-of-fold sobre TRAIN
    # (el script original lo elegía sobre test, lo que filtra información).
    oof = cross_val_predict(
        build_improved(), X_tr, y_tr, method="predict_proba",
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    thr = optimal_threshold(y_tr, oof)

    results = {
        "baseline": evaluate(y_te, baseline.predict_proba(X_te)[:, 1], 0.5),
        "improved": evaluate(y_te, improved.predict_proba(X_te)[:, 1], 0.5),
        "final": evaluate(y_te, improved.predict_proba(X_te)[:, 1], thr),
    }
    results = {k: _round(v) for k, v in results.items()}
    results["meta"] = {"n_train": len(train), "n_test": len(test),
                       "test_return_rate": round(float(np.mean(y_te)), 4),
                       "threshold_selection": "5-fold OOF en train, maximiza ahorro neto"}

    joblib.dump(baseline, ARTIFACTS / "baseline.joblib")
    joblib.dump(improved, ARTIFACTS / "improved.joblib")
    joblib.dump({"model": improved, "threshold": thr}, ARTIFACTS / "final.joblib")
    METRICS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    print(f"{'modelo':<10}{'thr':>6}{'acc':>8}{'prec':>8}{'rec':>8}{'f1':>8}{'auc':>8}{'ahorro $':>11}")
    for name in ("baseline", "improved", "final"):
        m = results[name]
        print(f"{name:<10}{m['threshold']:>6.2f}{m['accuracy']:>8.4f}{m['precision']:>8.4f}"
              f"{m['recall']:>8.4f}{m['f1']:>8.4f}{m['roc_auc']:>8.4f}{m['net_savings']:>11.2f}")
    print(f"Métricas: {METRICS_PATH}\nArtefactos: {ARTIFACTS}")
    return results


if __name__ == "__main__":
    main()
