# ============================================================
# HEART DISEASE PREDICTION - MAIN.PY
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc, roc_auc_score)

# Hyperparameter grid
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth'   : [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf' : [1, 2],
    'max_features': ['sqrt', 'log2'],
}

print("✅ Libraries imported successfully")
print(f"📋 Hyperparameter grid ready: {len(param_grid)} parameters")

# ============================================================
# Load dataset
# ============================================================

print("=" * 60)
print("📊 DATASET EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 60)

df = pd.read_csv('heart_10000.csv')
print(f"\n✅ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# Missing values and overview
missing = df.isnull().sum().sum()
print(f"\n🔍 Missing Values: {'None found!' if missing == 0 else missing}")

target_counts = df['target'].value_counts()
target_props  = df['target'].value_counts(normalize=True)
print(f"\n🔍 Target Distribution:")
for i in [0, 1]:
    label = "No Disease" if i == 0 else "Disease"
    print(f"   • {label}: {target_counts[i]} ({target_props[i]*100:.1f}%)")

# Key stats by target
print("\n📊 Key Stats by Target:")
for t in [0, 1]:
    label = "No Disease" if t == 0 else "Disease"
    sub = df[df['target'] == t]
    for col in ['age', 'chol', 'thalach', 'oldpeak']:
        print(f"   • {label} {col}: {sub[col].mean():.1f} ± {sub[col].std():.1f}")

# Plots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Heart Disease EDA", fontsize=14, fontweight='bold')

# Target distribution
bars = axes[0].bar(['No Disease', 'Disease'], target_counts.values,
                   color=['lightblue', 'lightcoral'], alpha=0.85)
axes[0].set_title('Target Distribution', fontweight='bold')
axes[0].set_ylabel('Count')
axes[0].grid(True, alpha=0.3, axis='y')
for bar, count in zip(bars, target_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f'{count}\n({count/len(df)*100:.1f}%)', ha='center', va='bottom')

# Feature correlations
correlations = df.corr()['target'].drop('target').sort_values()
colors = ['green' if c > 0 else 'red' for c in correlations]
axes[1].barh(correlations.index, correlations.values, color=colors, alpha=0.75)
axes[1].axvline(0, color='black', linewidth=0.8)
axes[1].set_title('Feature Correlations with Target', fontweight='bold')
axes[1].set_xlabel('Correlation')
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('eda_overview.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n✅ EDA complete! Ready for data cleaning.")

# ============================================================
# Data Cleaning
# ============================================================

df_clean = df.copy()

missing_before = df_clean.isnull().sum().sum()
print(f"\n📊 Initial Overview: {len(df_clean)} samples, {len(df_clean.columns)} features, missing: {missing_before}")

# Outlier handling
df_clean['chol']     = df_clean['chol'].clip(upper=600)
df_clean['trestbps'] = df_clean['trestbps'].clip(upper=200)

if missing_before > 0:
    imputer = SimpleImputer(strategy='median')
    df_clean = pd.DataFrame(imputer.fit_transform(df_clean), columns=df_clean.columns)

# Plot before vs after cleaning
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Before vs After Cleaning", fontsize=13, fontweight='bold')
for ax, col, cap in zip(axes, ['chol', 'trestbps'], [600, 200]):
    ax.hist(df[col], bins=30, alpha=0.6, label='Before', color='skyblue', edgecolor='black')
    ax.hist(df_clean[col], bins=30, alpha=0.6, label='After', color='lightgreen', edgecolor='black')
    ax.axvline(cap, color='orange', linestyle='--', linewidth=2, label=f'Cap ({cap})')
    ax.set_title(f'{col} Distribution')
    ax.legend()
plt.tight_layout()
plt.savefig('data_cleaning.png', dpi=150, bbox_inches='tight')
plt.show()

df_clean.to_csv('heart_cleaned.csv', index=False)
print("\n✅ Cleaning complete — saved to 'heart_cleaned.csv'")

# ============================================================
# Feature Engineering
# ============================================================

df_feat = df_clean.copy()
df_feat['chol_per_age'] = df_feat['chol'] / df_feat['age']
df_feat['bp_per_age']   = df_feat['trestbps'] / df_feat['age']
df_feat['age_thalach']  = df_feat['age'] * df_feat['thalach'] / 100
df_feat['cp_oldpeak']   = df_feat['cp'] * df_feat['oldpeak']
df_feat['risk_factors'] = (df_feat['cp'] > 1).astype(int) + \
                           (df_feat['exang'] == 1).astype(int) + \
                           (df_feat['ca'] > 0).astype(int)

# Age group dummies
df_feat['age_group'] = pd.cut(df_feat['age'], bins=[0, 40, 50, 60, 100],
                               labels=['<40', '40-50', '50-60', '60+'])
df_feat = pd.concat([df_feat, pd.get_dummies(df_feat['age_group'], prefix='age_group')], axis=1)
df_feat.drop('age_group', axis=1, inplace=True)

X = df_feat.drop('target', axis=1)
y = df_feat['target']

# ============================================================
# Train-Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ============================================================
# Feature Scaling
# ============================================================

numeric_cols = [c for c in ['age','trestbps','chol','thalach','oldpeak','ca',
                             'chol_per_age','bp_per_age','age_thalach','cp_oldpeak'] if c in X.columns]

scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled  = X_test.copy()
X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test_scaled[numeric_cols]  = scaler.transform(X_test[numeric_cols])

# ============================================================
# Baseline Random Forest
# ============================================================

rf_baseline = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_baseline.fit(X_train_scaled, y_train)
y_test_pred  = rf_baseline.predict(X_test_scaled)

# ============================================================
# Hyperparameter Tuning
# ============================================================

rf = RandomForestClassifier(random_state=42, n_jobs=-1)
grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1)
grid_search.fit(X_train_scaled, y_train)
best_rf = grid_search.best_estimator_

# ============================================================
# Evaluation
# ============================================================

y_test_pred_tuned  = best_rf.predict(X_test_scaled)
y_test_proba_tuned = best_rf.predict_proba(X_test_scaled)[:, 1]

metrics = {
    'Accuracy' : accuracy_score(y_test, y_test_pred_tuned),
    'Precision': precision_score(y_test, y_test_pred_tuned),
    'Recall'   : recall_score(y_test, y_test_pred_tuned),
    'F1-Score' : f1_score(y_test, y_test_pred_tuned),
    'ROC-AUC'  : roc_auc_score(y_test, y_test_proba_tuned)
}

# Confusion matrix plot
cm = confusion_matrix(y_test, y_test_pred_tuned)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Disease','Disease'], yticklabels=['No Disease','Disease'])
plt.title('Confusion Matrix — Tuned Model', fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix_tuned.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# Save Final Model
# ============================================================

final_model = RandomForestClassifier(**grid_search.best_params_, random_state=42)
final_model.fit(X_train_scaled, y_train)

model_artifacts = {
    'model'         : final_model,
    'scaler'        : scaler,
    'feature_names' : X.columns.tolist(),
    'numeric_cols'  : numeric_cols,
    'best_params'   : grid_search.best_params_,
    'metrics'       : metrics
}

joblib.dump(model_artifacts, 'heart_disease_model.pkl')

print("\n✅ Model saved as 'heart_disease_model.pkl'")
print(f"\n🎯 Final Model Performance:\n{metrics}")