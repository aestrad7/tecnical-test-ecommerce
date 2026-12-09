"""Evaluación: métricas de clasificación y de negocio, y búsqueda de umbral."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

COST_RETURN = 18
COST_INTERVENTION = 3
INTERVENTION_EFFECTIVENESS = 0.35


def business_savings(y_true, y_pred) -> dict:
    """Misma fórmula de costos que los scripts originales."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cost_tp = tp * (COST_INTERVENTION + (1 - INTERVENTION_EFFECTIVENESS) * COST_RETURN)
    total = cost_tp + fp * COST_INTERVENTION + fn * COST_RETURN
    without = (tp + fn) * COST_RETURN
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "total_cost": float(total), "cost_without_model": float(without),
            "net_savings": float(without - total)}


def evaluate(y_true, proba, threshold: float) -> dict:
    y_pred = (proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        **business_savings(y_true, y_pred),
    }


def optimal_threshold(y_true, proba, grid=None) -> float:
    """Umbral que maximiza el ahorro neto (se debe llamar con datos de train/OOF, no test)."""
    grid = np.arange(0.1, 0.9, 0.01) if grid is None else grid
    y_true = np.asarray(y_true)
    savings = [business_savings(y_true, (proba >= t).astype(int))["net_savings"] for t in grid]
    return float(grid[int(np.argmax(savings))])
