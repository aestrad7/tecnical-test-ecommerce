"""
- class_weight='balanced' to handle class imbalance
- OneHotEncoder instead of LabelEncoder for categorical features
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Load data
train = pd.read_csv('../data/ecommerce_returns_train.csv')
test = pd.read_csv('../data/ecommerce_returns_test.csv')

def preprocess(df, preprocessor=None, scaler=None, fit=False):
    """Preprocessing with OneHotEncoder"""
    df_processed = df.copy()

    # Handle missing sizes
    if df_processed['size_purchased'].notna().any():
        most_common_size = df_processed['size_purchased'].mode()[0]
        df_processed['size_purchased'] = df_processed['size_purchased'].fillna(most_common_size)

    # Define feature columns
    numeric_features = [
        'customer_age', 'customer_tenure_days', 'product_price',
        'days_since_last_purchase', 'previous_returns',
        'product_rating', 'discount_applied'
    ]
    categorical_features = ['product_category', 'size_purchased']

    if fit:
        # Create preprocessor with OneHotEncoder
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', 'passthrough', numeric_features),
                ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
            ]
        )
        X = preprocessor.fit_transform(df_processed)

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        y = df_processed['is_return']
        return X_scaled, y, preprocessor, scaler
    else:
        X = preprocessor.transform(df_processed)
        X_scaled = scaler.transform(X)
        y = df_processed['is_return']
        return X_scaled, y

# Prepare data
X_train, y_train, preprocessor, scaler = preprocess(train, fit=True)
X_test, y_test = preprocess(test, preprocessor, scaler, fit=False)

# Train improved model with class balancing
improved_model = LogisticRegression(
    random_state=42,
    max_iter=1000,
    class_weight='balanced'  # Key improvement
)
improved_model.fit(X_train, y_train)

# Predictions
y_pred = improved_model.predict(X_test)
y_pred_proba = improved_model.predict_proba(X_test)[:, 1]

# Evaluation
print("Improved Baseline Performance")
print("=" * 50)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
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
print(f"Cost per customer: ${total_cost/len(y_test):.2f}")

# Save artifacts in improved/ directory
joblib.dump(improved_model, 'improved/improved_model.pkl')
joblib.dump(preprocessor, 'improved/preprocessor.pkl')
joblib.dump(scaler, 'improved/scaler.pkl')

print("\n" + "=" * 50)
print("Model saved in improved/ directory")
print("Next: run optimal_threshold.py")
print("=" * 50)
