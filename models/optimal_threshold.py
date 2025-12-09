"""
Threshold Optimization Analysis
Find optimal classification threshold based on business costs
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve, confusion_matrix
import joblib

# Load test data
test = pd.read_csv('../data/ecommerce_returns_test.csv')

# Load trained model from improved/ directory
from baseline_improved_model import preprocess
model = joblib.load('improved/improved_model.pkl')
preprocessor = joblib.load('improved/preprocessor.pkl')
scaler = joblib.load('improved/scaler.pkl')

X_test, y_test = preprocess(test, preprocessor, scaler, fit=False)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Business parameters
COST_RETURN = 18
COST_INTERVENTION = 3
INTERVENTION_EFFECTIVENESS = 0.35

def calculate_roi(y_true, y_pred_proba, threshold):
    """Calculate ROI for a given threshold"""
    y_pred = (y_pred_proba >= threshold).astype(int)

    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    tp = ((y_pred == 1) & (y_true == 1)).sum()

    cost_tp = tp * (COST_INTERVENTION + (1 - INTERVENTION_EFFECTIVENESS) * COST_RETURN)
    cost_fp = fp * COST_INTERVENTION
    cost_fn = fn * COST_RETURN
    total_cost = cost_tp + cost_fp + cost_fn

    cost_without_model = (tp + fn) * COST_RETURN
    savings = cost_without_model - total_cost

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    return {
        'savings': savings,
        'precision': precision,
        'recall': recall,
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn
    }

# Test different thresholds
thresholds = np.arange(0.1, 0.9, 0.01)
results = []

for thresh in thresholds:
    result = calculate_roi(y_test, y_pred_proba, thresh)
    result['threshold'] = thresh
    results.append(result)

results_df = pd.DataFrame(results)

# Find optimal threshold
optimal_idx = results_df['savings'].idxmax()
optimal = results_df.iloc[optimal_idx]

print("Threshold Optimization Results")
print("=" * 50)
print(f"\nOptimal threshold: {optimal['threshold']:.3f}")
print(f"Precision: {optimal['precision']:.4f}")
print(f"Recall: {optimal['recall']:.4f}")
print(f"F1-Score: {2 * optimal['precision'] * optimal['recall'] / (optimal['precision'] + optimal['recall']):.4f}")
print(f"\nConfusion Matrix at optimal threshold:")
print(f"TP: {int(optimal['tp'])}, FP: {int(optimal['fp'])}")
print(f"FN: {int(optimal['fn'])}, TN: {int(optimal['tn'])}")
print(f"\nNet savings: ${optimal['savings']:,.2f}")
print(f"Savings per customer: ${optimal['savings']/len(y_test):.2f}")

# Visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Savings vs Threshold
ax1 = axes[0, 0]
ax1.plot(results_df['threshold'], results_df['savings'], linewidth=2)
ax1.axvline(optimal['threshold'], color='red', linestyle='--', label=f"Optimal: {optimal['threshold']:.3f}")
ax1.axvline(0.5, color='gray', linestyle='--', alpha=0.5, label='Default: 0.5')
ax1.axhline(0, color='black', linestyle='-', linewidth=0.5)
ax1.set_xlabel('Threshold')
ax1.set_ylabel('Net Savings ($)')
ax1.set_title('Threshold vs Net Savings')
ax1.legend()
ax1.grid(alpha=0.3)

# Plot 2: Precision-Recall Trade-off
ax2 = axes[0, 1]
ax2.plot(results_df['recall'], results_df['precision'], linewidth=2)
ax2.scatter(optimal['recall'], optimal['precision'], color='red', s=100, zorder=5, label='Optimal')
ax2.set_xlabel('Recall')
ax2.set_ylabel('Precision')
ax2.set_title('Precision-Recall Trade-off')
ax2.legend()
ax2.grid(alpha=0.3)

# Plot 3: ROC Curve
ax3 = axes[1, 0]
from sklearn.metrics import roc_auc_score
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
auc = roc_auc_score(y_test, y_pred_proba)
ax3.plot(fpr, tpr, linewidth=2, label=f'AUC = {auc:.3f}')
ax3.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
ax3.set_xlabel('False Positive Rate')
ax3.set_ylabel('True Positive Rate')
ax3.set_title('ROC Curve')
ax3.legend()
ax3.grid(alpha=0.3)

# Plot 4: Precision and Recall vs Threshold
ax4 = axes[1, 1]
ax4.plot(results_df['threshold'], results_df['precision'], label='Precision', linewidth=2)
ax4.plot(results_df['threshold'], results_df['recall'], label='Recall', linewidth=2)
ax4.axvline(optimal['threshold'], color='red', linestyle='--', alpha=0.5)
ax4.set_xlabel('Threshold')
ax4.set_ylabel('Score')
ax4.set_title('Precision & Recall vs Threshold')
ax4.legend()
ax4.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('improved/threshold_optimization.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved: improved/threshold_optimization.png")

# Save optimal threshold and results
np.save('improved/optimal_threshold.npy', optimal['threshold'])
results_df.to_csv('outputs/threshold_results.csv', index=False)

print("\nOptimal threshold saved in improved/ directory")
print("Results CSV saved in outputs/ directory")
print("Next: run final_model.py")
print("=" * 50)
