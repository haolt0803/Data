import joblib
import numpy as np
import pandas as pd
import os
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# === Config ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = Path(BASE_DIR) / "models"
FIGURES_DIR = Path(BASE_DIR) / "figures" / "stacking"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

numbers_extract = 42
frac = 1

print("="*70)
print("🏗️  TRAINING STACKING ENSEMBLE MODEL")
print("="*70)

# ======================================
# 1. LOAD BASE MODELS
# ======================================

print("\n📦 Loading base models...")

knn_candidates = [
    MODELS_DIR / f"knn_model_{numbers_extract}_frac_{frac}.pkl",
    MODELS_DIR / "knn_model.pkl"
]

svm_candidates = [
    MODELS_DIR / f"svm_model_{numbers_extract}_frac_{frac}.pkl",  # ← Simple SVM
    MODELS_DIR / "motion_svm_model.pkl",  # ← Complex SVM (fallback)
    MODELS_DIR / "svm_model.pkl"
]

rf_candidates = [
    MODELS_DIR / f"rf_model_{numbers_extract}_frac_{frac}.pkl",
    MODELS_DIR / "rf_model.pkl"
]

def load_model_with_fallback(candidates, model_name):
    """Try loading model from multiple possible paths"""
    for path in candidates: 
        if path.exists():
            print(f"✅ {model_name} loaded:  {path}")
            return joblib.load(path), path
    
    print(f"\n❌ ERROR: {model_name} model not found!")
    print(f"   Tried: {[str(p) for p in candidates]}")
    if model_name == "KNN": 
        print(f"   Run:  python training-knn.py")
    elif model_name == "SVM": 
        print(f"   Run:  python training-svm-simple.py")
    elif model_name == "RF":
        print(f"   Run: python training-random-forest.py")
    raise FileNotFoundError(f"{model_name} model not found")

# Load models
knn_model, knn_path = load_model_with_fallback(knn_candidates, "KNN")
svm_data, svm_path = load_model_with_fallback(svm_candidates, "SVM")
rf_model, rf_path = load_model_with_fallback(rf_candidates, "RF")

# ✅ SỬA: Handle both SVM structures
print(f"\n🔍 Checking SVM structure...")
if isinstance(svm_data, dict):
    # SVM Complex (old version with preprocessing)
    print(f"   ⚠️  SVM Complex detected (dict structure)")
    print(f"   → This may cause sample count mismatch!")
    print(f"   → Recommend using:  python training-svm-simple.py")
    svm_model = svm_data["model"]
    svm_is_complex = True
else: 
    # SVM Simple (new version - Pipeline)
    print(f"   ✅ SVM Simple detected (Pipeline structure)")
    svm_model = svm_data
    svm_is_complex = False

print(f"\n✅ All 3 base models loaded successfully!")


# ======================================
# 2. LOAD AND PREPARE DATA
# ======================================

print("\n📄 Loading dataset...")
df = pd.read_csv("gesture_data_09_10_2025.csv")

# Prepare data (20 features for KNN/RF/SVM-simple)
X = df.drop(['pose_label', 'instance_id'], axis=1)
y = df['pose_label']. values

# Split (SAME random_state as training)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"   Train samples: {len(X_train)}")
print(f"   Test samples: {len(X_test)}")
print(f"   Classes: {len(np.unique(y))}")
print(f"   Features: {X_train. shape[1]}")


# ======================================
# 3. GENERATE BASE MODEL PREDICTIONS
# ======================================

print("\n🔄 Generating base model predictions for meta-features...")

print("   [1/3] KNN predictions...")
knn_probs_train = knn_model.predict_proba(X_train)
knn_probs_test = knn_model.predict_proba(X_test)
print(f"      Shape: {knn_probs_train.shape}")

print("   [2/3] SVM predictions...")
try:
    svm_probs_train = svm_model. predict_proba(X_train)
    svm_probs_test = svm_model. predict_proba(X_test)
    print(f"      Shape: {svm_probs_train.shape}")
except Exception as e:
    print(f"      ❌ ERROR: {e}")
    if svm_is_complex:
        print(f"      → SVM Complex requires different preprocessing")
        print(f"      → Please use SVM Simple:  python training-svm-simple.py")
    raise

print("   [3/3] RF predictions...")
rf_probs_train = rf_model. predict_proba(X_train)
rf_probs_test = rf_model.predict_proba(X_test)
print(f"      Shape: {rf_probs_train.shape}")

# ✅ Validate shapes match
print(f"\n🔍 Validating sample counts...")
if not (knn_probs_train. shape[0] == svm_probs_train.shape[0] == rf_probs_train.shape[0]):
    print(f"   ❌ ERROR: Sample count mismatch!")
    print(f"      KNN: {knn_probs_train.shape[0]} samples")
    print(f"      SVM: {svm_probs_train.shape[0]} samples")
    print(f"      RF:   {rf_probs_train.shape[0]} samples")
    print(f"\n   → Solution: Use SVM Simple (python training-svm-simple.py)")
    raise ValueError("Sample count mismatch between models")

print(f"   ✅ All models have {knn_probs_train. shape[0]} train samples")

# Stack probabilities as meta-features
X_meta_train = np.hstack([knn_probs_train, svm_probs_train, rf_probs_train])
X_meta_test = np.hstack([knn_probs_test, svm_probs_test, rf_probs_test])

print(f"\n✅ Meta-features created:")
print(f"   Train shape: {X_meta_train. shape}")
print(f"   Test shape:   {X_meta_test. shape}")
print(f"   Features per model: {knn_probs_train.shape[1]} probabilities")
print(f"   Total meta-features: {X_meta_train.shape[1]} (= 3 models × {knn_probs_train. shape[1]} classes)")


# ======================================
# 4. TRAIN META-MODEL
# ======================================

print("\n🎓 Training meta-model (Logistic Regression)...")

meta_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    multi_class='multinomial',
    solver='lbfgs',
    C=1.0
)

meta_model.fit(X_meta_train, y_train)

cv_scores = cross_val_score(meta_model, X_meta_train, y_train, cv=5, scoring='accuracy')
print(f"✅ Meta-model trained!")
print(f"   CV Accuracy: {cv_scores. mean():.4f} (+/- {cv_scores.std():.4f})")


# ======================================
# 5. EVALUATE STACKING MODEL
# ======================================

print("\n📊 Evaluating stacking model...")

y_pred_stack = meta_model.predict(X_meta_test)
stack_accuracy = accuracy_score(y_test, y_pred_stack)

# Individual model accuracies
y_pred_knn = knn_model.predict(X_test)
y_pred_svm = svm_model.predict(X_test)
y_pred_rf = rf_model.predict(X_test)

knn_accuracy = accuracy_score(y_test, y_pred_knn)
svm_accuracy = accuracy_score(y_test, y_pred_svm)
rf_accuracy = accuracy_score(y_test, y_pred_rf)

print("\n" + "="*70)
print("📈 ACCURACY COMPARISON")
print("="*70)
print(f"   KNN:            {knn_accuracy:.4f} ({knn_accuracy*100:.2f}%)")
print(f"   SVM:           {svm_accuracy:.4f} ({svm_accuracy*100:.2f}%)")
print(f"   RandomForest:  {rf_accuracy:.4f} ({rf_accuracy*100:.2f}%)")
print(f"   STACKING:      {stack_accuracy:.4f} ({stack_accuracy*100:.2f}%) 🏆")

improvement_knn = (stack_accuracy - knn_accuracy) * 100
improvement_svm = (stack_accuracy - svm_accuracy) * 100
improvement_rf = (stack_accuracy - rf_accuracy) * 100

print(f"\n📊 Improvement over base models:")
print(f"   vs KNN: {improvement_knn:+.2f}%")
print(f"   vs SVM: {improvement_svm:+.2f}%")
print(f"   vs RF:   {improvement_rf:+.2f}%")
print("="*70)

report = classification_report(y_test, y_pred_stack, zero_division=0)
print("\n📋 Classification Report (Stacking):")
print(report)


# ======================================
# 6. SAVE STACKING MODEL
# ======================================

print("\n💾 Saving stacking model...")

stacking_data = {
    "base_models": {
        "knn": knn_model,
        "svm": svm_model,
        "rf": rf_model
    },
    "meta_model": meta_model,
    "classes": np.unique(y_train).tolist(),
    "base_model_paths": {
        "knn":  str(knn_path),
        "svm": str(svm_path),
        "rf": str(rf_path)
    },
    "training_info": {
        "train_samples": len(X_train),
        "test_samples":  len(X_test),
        "n_classes": len(np.unique(y_train)),
        "n_features": X_train.shape[1],
        "meta_features_dim": X_meta_train.shape[1],
        "cv_accuracy": cv_scores.mean(),
        "test_accuracy": stack_accuracy,
        "base_accuracies": {
            "knn": knn_accuracy,
            "svm": svm_accuracy,
            "rf": rf_accuracy
        },
        "svm_type": "complex" if svm_is_complex else "simple"
    }
}

stack_path = MODELS_DIR / f"full_stacking_model_{numbers_extract}_frac_{frac}.pkl"
joblib.dump(stacking_data, stack_path)

print(f"✅ Stacking model saved to: {stack_path}")


# ======================================
# 7. VISUALIZATION
# ======================================

print("\n📊 Generating visualizations...")

# 1️⃣ Accuracy Comparison
print("   [1/3] Plotting accuracy comparison...")
plt.figure(figsize=(10, 6))

models = ['KNN', 'SVM', 'RandomForest', 'STACKING']
accuracies = [knn_accuracy, svm_accuracy, rf_accuracy, stack_accuracy]
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

bars = plt.bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black')

for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.005,
             f'{acc:.4f}\n({acc*100:.2f}%)',
             ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.ylabel('Accuracy', fontsize=12)
plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
plt.ylim(0.85, 1.0)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()

accuracy_path = FIGURES_DIR / f"{numbers_extract}_frac_{frac}_stacking_accuracy_comparison.png"
plt.savefig(accuracy_path, dpi=150)
print(f"      ✅ Saved:  {accuracy_path}")
plt.close()


# 2️⃣ Confusion Matrix
print("   [2/3] Plotting confusion matrix...")
plt.figure(figsize=(12, 10))

cm = confusion_matrix(y_test, y_pred_stack)
labels = sorted(np.unique(y_test))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels,
            cbar_kws={'label': 'Count'}, linewidths=0.5)

plt.title(f"Confusion Matrix (Stacking Ensemble)\nTest Accuracy: {stack_accuracy:.2%}",
          fontsize=14, fontweight='bold')
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt. xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

cm_path = FIGURES_DIR / f"{numbers_extract}_frac_{frac}_stacking_confusion_matrix.png"
plt. savefig(cm_path, dpi=150)
print(f"      ✅ Saved: {cm_path}")
plt.close()


# 3️⃣ Classification Report
print("   [3/3] Saving classification report...")
report_path = FIGURES_DIR / f"{numbers_extract}_frac_{frac}_stacking_classification_report.txt"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("="*70 + "\n")
    f.write("STACKING ENSEMBLE MODEL - CLASSIFICATION REPORT\n")
    f.write("="*70 + "\n\n")
    
    f.write("BASE MODELS:\n")
    f.write(f"   - KNN:           {knn_accuracy:.4f} ({knn_accuracy*100:.2f}%)\n")
    f.write(f"   - SVM:          {svm_accuracy:.4f} ({svm_accuracy*100:.2f}%) {'[Complex]' if svm_is_complex else '[Simple]'}\n")
    f.write(f"   - RandomForest: {rf_accuracy:.4f} ({rf_accuracy*100:.2f}%)\n\n")
    
    f.write("STACKING ENSEMBLE:\n")
    f.write(f"   - Test Accuracy: {stack_accuracy:.4f} ({stack_accuracy*100:.2f}%)\n")
    f.write(f"   - CV Accuracy:   {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})\n\n")
    
    f.write("IMPROVEMENT:\n")
    f.write(f"   - vs KNN: {improvement_knn:+.2f}%\n")
    f.write(f"   - vs SVM:  {improvement_svm:+.2f}%\n")
    f.write(f"   - vs RF:  {improvement_rf:+.2f}%\n\n")
    
    f.write("="*70 + "\n")
    f.write("DETAILED CLASSIFICATION REPORT:\n")
    f.write("="*70 + "\n\n")
    f.write(report)

print(f"      ✅ Saved: {report_path}")


# ======================================
# 8. SUMMARY
# ======================================

print("\n" + "="*70)
print("🎉 STACKING MODEL TRAINING COMPLETE!")
print("="*70)
print(f"\n📦 Model saved to:          {stack_path}")
print(f"📊 Visualizations saved to:  {FIGURES_DIR}/")
print(f"\n🏆 Final Results:")
print(f"   Best single model:    {max(knn_accuracy, svm_accuracy, rf_accuracy):.4f}")
print(f"   Stacking ensemble:   {stack_accuracy:.4f}")

if stack_accuracy > max(knn_accuracy, svm_accuracy, rf_accuracy):
    improvement = (stack_accuracy - max(knn_accuracy, svm_accuracy, rf_accuracy)) * 100
    print(f"   ✅ Stacking improves by +{improvement:.2f}%!")
else:
    print(f"   ⚠️  Stacking did not improve")

print("\n" + "="*70)