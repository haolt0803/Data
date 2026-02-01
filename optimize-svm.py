import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, f1_score
import joblib
import time

# === Config ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = Path(BASE_DIR) / "models"
RESULTS_DIR = Path(BASE_DIR) / "training_results"

LEFT_COLS = [f"left_finger_state_{i}" for i in range(5)]
RIGHT_COLS = [f"right_finger_state_{i}" for i in range(5)]
MOTION_COLS = ["main_axis_x", "main_axis_y", "delta_x", "delta_y"]

DELTA_WEIGHT = 15.0
MIN_DELTA_MAG = 0.001

RESULTS_DIR.mkdir(exist_ok=True)

print("="*70)
print("🎯 SVM ONE-VS-REST OPTIMIZATION (CORRECT VERSION)")
print("="*70)


# ======================================
# 1. DATA PREPARATION
# ======================================

def prepare_features_svm_complex(df_input, scaler=None, fit_scaler=False):
    """Prepare features with SVM Complex preprocessing"""
    df = df_input.reset_index(drop=True).copy()
    
    for col in LEFT_COLS + RIGHT_COLS:
        df[col] = df[col].fillna(0).astype(int)
    
    delta_x_series = df["delta_x"].astype(float)
    delta_y_series = df["delta_y"].astype(float)
    axis_x = (delta_x_series.abs() >= delta_y_series.abs()).astype(int)
    axis_y = 1 - axis_x
    df["main_axis_x"] = axis_x.astype(float)
    df["main_axis_y"] = axis_y.astype(float)
    df.loc[axis_x == 1, "delta_x"] = delta_x_series[axis_x == 1]
    df.loc[axis_x == 1, "delta_y"] = 0.0
    df.loc[axis_x == 0, "delta_y"] = delta_y_series[axis_x == 0]
    df.loc[axis_x == 0, "delta_x"] = 0.0
    
    df["delta_mag"] = np.sqrt(df["delta_x"] ** 2 + df["delta_y"] ** 2)
    kept_indices = df[df["delta_mag"] >= MIN_DELTA_MAG].index.values
    df = df[df["delta_mag"] >= MIN_DELTA_MAG].reset_index(drop=True)
    df = df.drop(columns=["delta_mag"])
    
    df.loc[:, "delta_x"] = df["delta_x"] * DELTA_WEIGHT
    df.loc[:, "delta_y"] = df["delta_y"] * DELTA_WEIGHT
    
    df["motion_left"] = (df["delta_x"] < 0).astype(float) * DELTA_WEIGHT
    df["motion_right"] = (df["delta_x"] > 0).astype(float) * DELTA_WEIGHT
    df["motion_up"] = (df["delta_y"] < 0).astype(float) * DELTA_WEIGHT
    df["motion_down"] = (df["delta_y"] > 0).astype(float) * DELTA_WEIGHT
    
    finger_feats = df[LEFT_COLS + RIGHT_COLS].values.astype(float)
    motion_feats = df[MOTION_COLS + ["motion_left", "motion_right", "motion_up", "motion_down"]].values.astype(float)
    
    if fit_scaler:
        scaler = StandardScaler()
        motion_scaled = scaler.fit_transform(motion_feats)
    else:
        motion_scaled = scaler.transform(motion_feats)
    
    X = np.hstack([finger_feats, motion_scaled])
    labels = df["pose_label"].values
    
    return X, labels, kept_indices, scaler


print("\n📄 Loading dataset...")
df = pd.read_csv("gesture_data_09_10_2025.csv")

df_train, df_test = train_test_split(
    df, test_size=0.2, stratify=df['pose_label'], random_state=42
)

print(f"   Train/Test split: {len(df_train)} / {len(df_test)}")

X_train, y_train, _, scaler = prepare_features_svm_complex(df_train, fit_scaler=True)
X_test, y_test, _, _ = prepare_features_svm_complex(df_test, scaler=scaler)

print(f"   After preprocessing: {len(X_train)} train, {len(X_test)} test")

label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

classes = label_encoder.classes_
print(f"   Classes: {len(classes)} gestures")


# ======================================
# 2. DETECT STATIC/DYNAMIC GESTURES
# ======================================

print("\n🔍 Analyzing gesture types...")

gesture_stats = {}
for gesture in classes:
    gesture_mask = (y_train == gesture)
    n_samples = gesture_mask.sum()
    
    # Simple heuristic: gestures with "present", "end", "start" are static
    is_static = any(keyword in gesture.lower() for keyword in ['present', 'end', 'start'])
    
    gesture_stats[gesture] = {
        'samples': n_samples,
        'is_static': is_static
    }

static_gestures = [g for g, stats in gesture_stats.items() if stats['is_static']]
dynamic_gestures = [g for g, stats in gesture_stats.items() if not stats['is_static']]

print(f"   Static gestures ({len(static_gestures)}): {static_gestures}")
print(f"   Dynamic gestures ({len(dynamic_gestures)}): {dynamic_gestures}")


# ======================================
# 3. ✅ PER-GESTURE OVR OPTIMIZATION
# ======================================

print("\n" + "="*70)
print("🎯 ONE-VS-REST: PER-GESTURE OPTIMIZATION")
print("="*70)

per_gesture_models = {}
per_gesture_results = []

for gesture_idx, gesture in enumerate(classes, 1):
    print(f"\n[{gesture_idx}/{len(classes)}] Optimizing: {gesture}")
    
    # ✅ CREATE BINARY LABELS (One-vs-Rest)
    y_train_binary = (y_train == gesture).astype(int)
    y_test_binary = (y_test == gesture).astype(int)
    
    n_positive = y_train_binary.sum()
    n_negative = len(y_train_binary) - n_positive
    imbalance_ratio = n_negative / n_positive if n_positive > 0 else 1
    
    print(f"   Samples: {n_positive} pos / {n_negative} neg (ratio 1:{imbalance_ratio:.1f})")
    
    # ✅ ADAPTIVE HYPERPARAMETER GRID
    if gesture in static_gestures:
        param_grid = {
            'C': [1, 10, 50, 100, 200],
            'gamma': ['scale', 0.01, 0.05, 0.1, 0.5],
            'kernel': ['rbf'],
            'class_weight': ['balanced']
        }
        strategy = "STATIC"
    elif imbalance_ratio > 6:
        param_grid = {
            'C': [10, 50, 100, 200, 500],
            'gamma': ['scale', 0.001, 0.01, 0.05, 0.1],
            'kernel': ['rbf'],
            'class_weight': ['balanced']
        }
        strategy = "IMBALANCED"
    else:
        param_grid = {
            'C': [0.1, 1, 10, 50, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 0.5],
            'kernel': ['rbf'],
            'class_weight': [None, 'balanced']
        }
        strategy = "BALANCED"
    
    print(f"   Strategy: {strategy}")
    
    # ✅ GRID SEARCH FOR THIS GESTURE ONLY
    svm = SVC(probability=True, random_state=42, cache_size=1000)
    
    grid = GridSearchCV(
        svm,
        param_grid,
        cv=5,
        scoring='f1',  # F1 better for binary classification
        n_jobs=-1,
        verbose=0
    )
    
    start_time = time.time()
    grid.fit(X_train, y_train_binary)  # ✅ Train on BINARY labels!
    elapsed = time.time() - start_time
    
    # Evaluate
    y_pred_binary = grid.best_estimator_.predict(X_test)
    f1 = f1_score(y_test_binary, y_pred_binary, zero_division=0)
    
    print(f"   Best: C={grid.best_params_['C']}, gamma={grid.best_params_['gamma']}")
    print(f"   CV F1: {grid.best_score_:.4f}, Test F1: {f1:.4f} ({elapsed:.1f}s)")
    
    # Store
    per_gesture_models[gesture] = grid.best_estimator_
    per_gesture_results.append({
        'gesture': gesture,
        'strategy': strategy,
        'n_positive': n_positive,
        'best_C': grid.best_params_['C'],
        'best_gamma': grid.best_params_['gamma'],
        'cv_f1': grid.best_score_,
        'test_f1': f1
    })

# Save results
results_df = pd.DataFrame(per_gesture_results)
results_path = RESULTS_DIR / "ovr_per_gesture_optimization.csv"
results_df.to_csv(results_path, index=False)

print(f"\n✅ Per-gesture optimization complete!")
print(f"   Avg CV F1: {results_df['cv_f1'].mean():.4f}")
print(f"   Avg Test F1: {results_df['test_f1'].mean():.4f}")


# ======================================
# 4. ✅ BUILD OVR CLASSIFIER
# ======================================

print("\n" + "="*70)
print("🏗️  BUILDING OVR CLASSIFIER")
print("="*70)

class OptimizedOVR:
    """Custom OVR with per-gesture optimized models"""
    
    def __init__(self, per_gesture_models, label_encoder):
        self.models = per_gesture_models
        self.label_encoder = label_encoder
        self.classes_ = label_encoder.classes_
    
    def predict_proba(self, X):
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        probas = np.zeros((n_samples, n_classes))
        
        for idx, gesture in enumerate(self.classes_):
            model = self.models[gesture]
            proba_positive = model.predict_proba(X)[:, 1]  # Prob of "gesture present"
            probas[:, idx] = proba_positive
        
        # Normalize
        probas_sum = probas.sum(axis=1, keepdims=True)
        probas_sum[probas_sum == 0] = 1
        probas = probas / probas_sum
        
        return probas
    
    def predict(self, X):
        probas = self.predict_proba(X)
        y_pred_encoded = probas.argmax(axis=1)
        return self.label_encoder.inverse_transform(y_pred_encoded)


ovr_classifier = OptimizedOVR(per_gesture_models, label_encoder)

# ✅ EVALUATE OVR
y_pred_ovr = ovr_classifier.predict(X_test)
accuracy_ovr = accuracy_score(y_test, y_pred_ovr)

print(f"\n📊 OVR Test Accuracy: {accuracy_ovr:.4f} ({accuracy_ovr*100:.2f}%)")

report = classification_report(y_test, y_pred_ovr, zero_division=0)
print("\n" + report)


# ======================================
# 5. COMPARE WITH BASELINES
# ======================================

print("\n" + "="*70)
print("🏁 COMPARISON")
print("="*70)

knn_model = joblib.load(MODELS_DIR / "knn_model_42_frac_1.pkl")
rf_model = joblib.load(MODELS_DIR / "rf_model_42_frac_1.pkl")

X_test_knn_rf = df_test.drop(['pose_label', 'instance_id'], axis=1).reset_index(drop=True)
_, _, svm_test_indices, _ = prepare_features_svm_complex(df_test, scaler=scaler)
X_test_knn_rf_aligned = X_test_knn_rf.iloc[svm_test_indices]

y_pred_knn = knn_model.predict(X_test_knn_rf_aligned)
y_pred_rf = rf_model.predict(X_test_knn_rf_aligned)

acc_knn = accuracy_score(y_test, y_pred_knn)
acc_rf = accuracy_score(y_test, y_pred_rf)

print(f"\n📊 Results (on {len(y_test)} samples):")
print(f"   KNN:              {acc_knn:.4f} ({acc_knn*100:.2f}%)")
print(f"   RandomForest:     {acc_rf:.4f} ({acc_rf*100:.2f}%)")
print(f"   SVM (original):   0.9478 (94.78%)")
print(f"   SVM-OVR:          {accuracy_ovr:.4f} ({accuracy_ovr*100:.2f}%) 🏆")

if accuracy_ovr > acc_rf:
    diff = (accuracy_ovr - acc_rf) * 100
    print(f"\n🎉 SUCCESS! SVM-OVR beats RF by +{diff:.2f}%!")
else:
    diff = (acc_rf - accuracy_ovr) * 100
    print(f"\n⚠️  RF still ahead by {diff:.2f}%")


# ======================================
# 6. SAVE MODEL
# ======================================

print("\n💾 Saving SVM-OVR model...")

model_data = {
    "ovr_classifier": ovr_classifier,
    "per_gesture_models": per_gesture_models,
    "label_encoder": label_encoder,
    "scaler": scaler,
    "finger_cols": LEFT_COLS + RIGHT_COLS,
    "motion_cols": MOTION_COLS,
    "delta_weight": DELTA_WEIGHT,
    "min_delta_mag": MIN_DELTA_MAG,
    "static_gestures": static_gestures,
    "test_accuracy": accuracy_ovr
}

model_path = MODELS_DIR / "motion_svm_ovr_optimized.pkl"
with open(model_path, "wb") as f:
    pickle.dump(model_data, f)

print(f"✅ Saved to: {model_path}")
print("="*70)