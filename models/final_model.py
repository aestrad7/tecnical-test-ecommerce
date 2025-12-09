"""
Final Model - Logistic Regression with optimal threshold
Applies the optimal threshold found in threshold optimization
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Load test data
test = pd.read_csv('../data/ecommerce_returns_test.csv')

# Load model and optimal threshold from improved/ directory
from baseline_improved_model import preprocess
model = joblib.load('improved/improved_model.pkl')
preprocessor = joblib.load('improved/preprocessor.pkl')
scaler = joblib.load('improved/scaler.pkl')
optimal_threshold = np.load('improved/optimal_threshold.npy')

X_test, y_test = preprocess(test, preprocessor, scaler, fit=False)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Apply optimal threshold
y_pred_optimal = (y_pred_proba >= optimal_threshold).astype(int)

# Evaluation
print("Final Model Performance (Optimal Threshold)")
print("=" * 50)
print(f"Threshold used: {optimal_threshold:.3f}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_optimal):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_optimal))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_optimal)
print("\nConfusion Matrix:")
print(cm)
print(f"\nTN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}")

# Business metrics
COST_RETURN = 18
COST_INTERVENTION = 3
INTERVENTION_EFFECTIVENESS = 0.35

tn, fp, fn, tp = cm.ravel()
cost_tp = tp * (COST_INTERVENTION + (1 - INTERVENTION_EFFECTIVENESS) * COST_RETURN)
cost_fp = fp * COST_INTERVENTION
cost_fn = fn * COST_RETURN
total_cost = cost_tp + cost_fp + cost_fn

cost_without_model = (tp + fn) * COST_RETURN
savings = cost_without_model - total_cost

print("\nBusiness Impact:")
print(f"Total cost with model: ${total_cost:,.2f}")
print(f"Cost without model: ${cost_without_model:,.2f}")
print(f"Net savings: ${savings:,.2f}")
print(f"Savings per customer: ${savings/len(y_test):.2f}")

# Comparison with default threshold
y_pred_default = model.predict(X_test)
cm_default = confusion_matrix(y_test, y_pred_default)
tn_d, fp_d, fn_d, tp_d = cm_default.ravel()

cost_tp_d = tp_d * (COST_INTERVENTION + (1 - INTERVENTION_EFFECTIVENESS) * COST_RETURN)
cost_fp_d = fp_d * COST_INTERVENTION
cost_fn_d = fn_d * COST_RETURN
total_cost_d = cost_tp_d + cost_fp_d + cost_fn_d
savings_d = cost_without_model - total_cost_d

print("\nComparison: Default (0.5) vs Optimal Threshold")
print("-" * 50)
print(f"{'Metric':<20} {'Default':>12} {'Optimal':>12}")
print("-" * 50)
print(f"{'Threshold':<20} {0.5:>12.3f} {optimal_threshold:>12.3f}")
print(f"{'True Positives':<20} {tp_d:>12} {tp:>12}")
print(f"{'False Positives':<20} {fp_d:>12} {fp:>12}")
print(f"{'False Negatives':<20} {fn_d:>12} {fn:>12}")
print(f"{'Total Cost':<20} ${total_cost_d:>11,.2f} ${total_cost:>11,.2f}")
print(f"{'Net Savings':<20} ${savings_d:>11,.2f} ${savings:>11,.2f}")
print("-" * 50)

# Save final predictions and metadata in outputs/ directory
final_results = pd.DataFrame({
    'order_id': test['order_id'],
    'actual': y_test,
    'predicted_proba': y_pred_proba,
    'predicted': y_pred_optimal
})
final_results.to_csv('outputs/predictions.csv', index=False)

# Save final configuration
with open('final/config.txt', 'w') as f:
    f.write(f"Optimal Threshold: {optimal_threshold:.6f}\n")
    f.write(f"Precision: {tp/(tp+fp):.4f}\n")
    f.write(f"Recall: {tp/(tp+fn):.4f}\n")
    f.write(f"Net Savings: ${savings:.2f}\n")

print("\n" + "=" * 50)
print("Final model evaluation complete")
print("Predictions saved in outputs/ directory")
print("Configuration saved in final/ directory")
print("=" * 50)
