# File: training-svm-simple.py

import joblib
import numpy as np
import pandas as pd
import os
from pathlib import Path
from sklearn.svm import SVC
from sklearn. model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn. pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# === Config ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = Path(BASE_DIR) / "models"
FIGURES_DIR = Path(BASE_DIR) / "figures" / "svm"

MODELS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

numbers_extract = 42
frac = 1
draw_chart = True

print("="*70)
print("🏗️  TRAINING SVM (SIMPLE - 20 FEATURES)")
print("="*70)

# === Load Data (SAME as KNN/RF) ===
print("\n📄 Loading dataset...")
df = pd.read_csv('gesture_data_09_10_2025.csv')

X = df.drop(['pose_label', 'instance_id'], axis=1)
y = df['pose_label']

print(f"   Features: {X.shape[1]}")
print(f"   Samples: {len(df)}")
print(f"   Classes: {len(y. unique())}")

# === Split (SAME random_state as KNN/RF) ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"   Train:  {len(X_train)}, Test: {len(X_test)}")

# === Build Pipeline (SAME structure as KNN/RF) ===
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(probability=True, random_state=42))
])

# === GridSearch ===
print("\n🔍 GridSearch for best hyperparameters...")

param_grid = {
    'svm__C': [0.1, 1, 10, 100],
    'svm__gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
    'svm__kernel':  ['rbf', 'linear']
}

grid_search = GridSearchCV(
    pipe, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1
)

grid_search.fit(X_train, y_train)

# === Best Model ===
best_model = grid_search.best_estimator_

print("\n✅ Best Model Found!")
print(f"   Best Params: {grid_search.best_params_}")
print(f"   Best CV Accuracy: {grid_search.best_score_:.4f}")

# === Evaluate ===
y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\n📊 Test Results:")
print(f"   Accuracy: {accuracy:.4f}")
print("\n" + report)

# === Save Model ===
model_path = MODELS_DIR / f"svm_model_{numbers_extract}_frac_{frac}.pkl"
scaler_path = MODELS_DIR / "svm_scaler_simple.pkl"

joblib.dump(best_model, model_path)
joblib.dump(best_model.named_steps['scaler'], scaler_path)

print(f"\n💾 Models saved:")
print(f"   {model_path}")
print(f"   {scaler_path}")

# === Visualization ===
if draw_chart:
    print("\n📊 Generating visualizations...")
    
    # 1️⃣ Classification Report
    print("   [1/4] Saving classification report...")
    report_path = FIGURES_DIR / f"{numbers_extract}_frac_{frac}_classification_report.txt"
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== SVM Classification Report (Simple - 20 Features) ===\n\n")
        f.write(report)
        f.write(f"\nTest Accuracy: {accuracy:.4f}\n\n")
        f.write("="*60 + "\n")
        f.write("Best Hyperparameters:\n")
        f.write(f"  Kernel: {grid_search.best_params_['svm__kernel']}\n")
        f.write(f"  C: {grid_search.best_params_['svm__C']}\n")
        f.write(f"  Gamma: {grid_search.best_params_['svm__gamma']}\n")
        f.write(f"  CV Accuracy: {grid_search. best_score_:.4f}\n")
    
    print(f"      ✅ Saved: {report_path}")
    
    # 2️⃣ Confusion Matrix
    print("   [2/4] Plotting confusion matrix...")
    plt.figure(figsize=(12, 10))
    
    cm = confusion_matrix(y_test, y_pred)
    labels = sorted(y. unique())
    
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'}, linewidths=0.5)
    
    plt.title(f"Confusion Matrix (SVM - Simple)\nTest Accuracy: {accuracy:.2%}",
              fontsize=14, fontweight='bold')
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt. xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_path = FIGURES_DIR / f"{numbers_extract}_frac_{frac}_confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    print(f"      ✅ Saved: {cm_path}")
    plt.close()
    
    # 3️⃣ Accuracy vs Kernel
    print("   [3/4] Plotting accuracy comparison...")
    results_df = pd.DataFrame(grid_search.cv_results_)
    kernel_results = results_df. groupby('param_svm__kernel')['mean_test_score'].agg(['mean', 'std']).sort_values('mean', ascending=False)
    
    plt.figure(figsize=(10, 6))
    
    x_pos = np.arange(len(kernel_results))
    plt.bar(x_pos, kernel_results['mean'], yerr=kernel_results['std'],
            alpha=0.8, capsize=10, color=['#1f77b4', '#ff7f0e'])
    
    plt.xlabel("Kernel Type", fontsize=12)
    plt.ylabel("Mean CV Accuracy", fontsize=12)
    plt.title("SVM Hyperparameter Tuning:  Accuracy by Kernel",
              fontsize=14, fontweight='bold')
    plt.xticks(x_pos, kernel_results. index)
    plt.grid(axis='y', alpha=0.3)
    
    # Highlight best
    best_kernel = grid_search.best_params_['svm__kernel']
    best_acc = kernel_results.loc[best_kernel, 'mean']
    best_pos = list(kernel_results.index).index(best_kernel)
    plt.scatter([best_pos], [best_acc], color='red', s=200, zorder=5,
                label=f'Best:  {best_kernel} (acc={best_acc:.4f})', marker='*')
    
    # Add value labels
    for i, (mean_val, std_val) in enumerate(zip(kernel_results['mean'], kernel_results['std'])):
        plt.text(i, mean_val + std_val + 0.01, f'{mean_val:.3f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.legend(fontsize=11)
    plt.tight_layout()
    
    accuracy_path = FIGURES_DIR / f"{numbers_extract}_frac_{frac}_accuracy_n_neighbors.png"
    plt.savefig(accuracy_path, dpi=150)
    print(f"      ✅ Saved: {accuracy_path}")
    plt.close()
    
    # 4️⃣ Learning Curve
    print("   [4/4] Plotting learning curve...")
    from sklearn.model_selection import learning_curve
    
    train_sizes, train_scores, test_scores = learning_curve(
        best_model, X, y, cv=5, scoring='accuracy',
        train_sizes=np. linspace(0.1, 1.0, 10), n_jobs=-1, random_state=42
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, 'o-', label='Training Accuracy',
             color='blue', linewidth=2, markersize=6)
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                     alpha=0.15, color='blue')
    plt.plot(train_sizes, test_mean, 'o-', label='Validation Accuracy',
             color='red', linewidth=2, markersize=6)
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std,
                     alpha=0.15, color='red')
    
    plt.title("Learning Curve (SVM - Simple)", fontsize=14, fontweight='bold')
    plt.xlabel("Training Set Size", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    learning_path = FIGURES_DIR / f"{numbers_extract}_frac_{frac}_learning_curve.png"
    plt. savefig(learning_path, dpi=150)
    print(f"      ✅ Saved: {learning_path}")
    plt.close()

print("\n" + "="*70)
print("✅ SVM (Simple) Training Complete!")
print("="*70)
print(f"   Model: {model_path}")
print(f"   Figures: {FIGURES_DIR}/")
print(f"   Test Accuracy: {accuracy:.4f}")
print("="*70)