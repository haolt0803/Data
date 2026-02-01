import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.metrics import accuracy_score
import os

# === Config ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = Path(BASE_DIR) / "models"
RESULTS_DIR = Path(BASE_DIR) / "training_results"

RESULTS_DIR.mkdir(exist_ok=True)

# SVM Complex preprocessing constants
LEFT_COLS = [f"left_finger_state_{i}" for i in range(5)]
RIGHT_COLS = [f"right_finger_state_{i}" for i in range(5)]
MOTION_COLS = ["main_axis_x", "main_axis_y", "delta_x", "delta_y"]
DELTA_WEIGHT = 15.0
MIN_DELTA_MAG = 0.001

print("="*70)
print("🧪 MCNEMAR TEST - SVM COMPLEX vs KNN vs RF")
print("="*70)

# ======================================
# 1. LOAD MODELS
# ======================================

print("\n📦 Loading models...")

knn_path = MODELS_DIR / "knn_model_42_frac_1.pkl"
rf_path = MODELS_DIR / "rf_model_42_frac_1.pkl"
svm_complex_path = MODELS_DIR / "motion_svm_model.pkl"
scaler_path = MODELS_DIR / "motion_scaler.pkl"

knn_model = joblib.load(knn_path)
rf_model = joblib.load(rf_path)
svm_data = joblib.load(svm_complex_path)
svm_scaler = joblib. load(scaler_path)

svm_model = svm_data["model"]
label_encoder = svm_data["label_encoder"]

print("✅ All 3 models loaded!")
print(f"   KNN:  {knn_path}")
print(f"   RF:    {rf_path}")
print(f"   SVM Complex: {svm_complex_path}")


# ======================================
# 2. PREPARE DATA FOR SVM COMPLEX
# ======================================

def prepare_features_svm_complex(df_input):
    """
    Prepare features SAME way as SVM Complex training. 
    Returns:  X, labels, kept_row_indices_within_input
    """
    df = df_input.reset_index(drop=True).copy()  # ✅ Reset index to 0-N
    
    # Finger features
    for col in LEFT_COLS + RIGHT_COLS:
        df[col] = df[col]. fillna(0).astype(int)
    
    # Motion preprocessing
    delta_x_series = df["delta_x"].astype(float)
    delta_y_series = df["delta_y"].astype(float)
    axis_x = (delta_x_series. abs() >= delta_y_series.abs()).astype(int)
    axis_y = 1 - axis_x
    df["main_axis_x"] = axis_x. astype(float)
    df["main_axis_y"] = axis_y.astype(float)
    df. loc[axis_x == 1, "delta_x"] = delta_x_series[axis_x == 1]
    df.loc[axis_x == 1, "delta_y"] = 0.0
    df.loc[axis_x == 0, "delta_y"] = delta_y_series[axis_x == 0]
    df.loc[axis_x == 0, "delta_x"] = 0.0
    
    # Filter by delta magnitude
    df["delta_mag"] = np.sqrt(df["delta_x"] ** 2 + df["delta_y"] ** 2)
    
    # ✅ Track which rows we keep BEFORE dropping
    kept_indices = df[df["delta_mag"] >= MIN_DELTA_MAG]. index. values
    
    df = df[df["delta_mag"] >= MIN_DELTA_MAG].reset_index(drop=True)
    df = df.drop(columns=["delta_mag"])
    
    # Scale deltas
    df. loc[: , "delta_x"] = df["delta_x"] * DELTA_WEIGHT
    df. loc[:, "delta_y"] = df["delta_y"] * DELTA_WEIGHT
    
    # Motion direction features
    df["motion_left"] = (df["delta_x"] < 0).astype(float) * DELTA_WEIGHT
    df["motion_right"] = (df["delta_x"] > 0).astype(float) * DELTA_WEIGHT
    df["motion_up"] = (df["delta_y"] < 0).astype(float) * DELTA_WEIGHT
    df["motion_down"] = (df["delta_y"] > 0).astype(float) * DELTA_WEIGHT
    
    # Combine features
    finger_feats = df[LEFT_COLS + RIGHT_COLS]. values. astype(float)
    motion_feats = df[MOTION_COLS + ["motion_left", "motion_right", "motion_up", "motion_down"]].values.astype(float)
    
    motion_scaled = svm_scaler.transform(motion_feats)
    X = np.hstack([finger_feats, motion_scaled])
    
    labels = df["pose_label"].values
    
    return X, labels, kept_indices


print("\n📄 Loading dataset...")
df = pd.read_csv("gesture_data_09_10_2025.csv")

print(f"   Original dataset: {len(df)} samples")


# ======================================
# 3. SPLIT DATA
# ======================================

print("\n✂️  Splitting data...")

# Split BEFORE preprocessing
df_train, df_test = train_test_split(
    df, test_size=0.2, stratify=df['pose_label'], random_state=42
)

print(f"   Train/Test split: {len(df_train)} / {len(df_test)}")

# Prepare KNN/RF data (20 features - no preprocessing)
X_knn_test = df_test. drop(['pose_label', 'instance_id'], axis=1).reset_index(drop=True)
y_knn_rf_test = df_test['pose_label'].values

# ✅ Prepare SVM Complex data (pass ONLY df_test, will return indices relative to df_test)
X_svm_test, y_svm_test, svm_kept_indices = prepare_features_svm_complex(df_test)

print(f"\n📊 Test set sizes:")
print(f"   Original test set:         {len(df_test)}")
print(f"   After SVM preprocessing: {len(X_svm_test)}")
print(f"   Dropped by SVM:          {len(df_test) - len(X_svm_test)}")

# ✅ Create aligned datasets using kept_indices
X_knn_test_aligned = X_knn_test. iloc[svm_kept_indices]
y_true = y_knn_rf_test[svm_kept_indices]

print(f"\n✅ Aligned datasets:")
print(f"   Samples: {len(X_knn_test_aligned)}")
print(f"   (Comparing on samples where SVM has predictions)")


# ======================================
# 4. GENERATE PREDICTIONS
# ======================================

print("\n🔄 Generating predictions...")

print("   [1/3] KNN predictions...")
y_knn = knn_model.predict(X_knn_test_aligned)

print("   [2/3] RF predictions...")
y_rf = rf_model.predict(X_knn_test_aligned)

print("   [3/3] SVM Complex predictions...")
# SVM model expects encoded labels, returns encoded predictions
y_svm_encoded = svm_model.predict(X_svm_test)
y_svm = label_encoder.inverse_transform(y_svm_encoded)

print("🎯 All predictions ready!")

# ✅ Debug: Check alignment
print(f"\n🔍 Verification:")
print(f"   y_true length:     {len(y_true)}")
print(f"   y_knn length:     {len(y_knn)}")
print(f"   y_rf length:      {len(y_rf)}")
print(f"   y_svm length:     {len(y_svm)}")
print(f"   y_svm_test length: {len(y_svm_test)}")

# ✅ CRITICAL: Check if y_svm_test matches y_true
print(f"\n🔬 Label matching:")
print(f"   y_true (first 5):     {y_true[:5]}")
print(f"   y_svm_test (first 5): {y_svm_test[:5]}")
print(f"   Labels match:  {np.array_equal(y_true, y_svm_test)}")

# Use y_svm_test as ground truth (from preprocessing)
y_ground_truth = y_svm_test

# Calculate accuracies
accuracies = {
    'KNN': accuracy_score(y_ground_truth, y_knn),
    'RandomForest': accuracy_score(y_ground_truth, y_rf),
    'SVM_Complex': accuracy_score(y_ground_truth, y_svm)
}

print("\n📊 Prediction accuracies:")
for model, acc in accuracies.items():
    print(f"   {model: <15} {acc:.4f} ({acc*100:.2f}%)")


# ======================================
# 5. MCNEMAR TEST FUNCTION
# ======================================

def run_mcnemar_test(name1, name2, y_model1, y_model2, y_true):
    """Run McNemar test to compare two models"""
    both_correct = 0
    model1_correct_model2_wrong = 0
    model1_wrong_model2_correct = 0
    both_wrong = 0

    for yt, y1, y2 in zip(y_true, y_model1, y_model2):
        m1_correct = (y1 == yt)
        m2_correct = (y2 == yt)

        if m1_correct and m2_correct:
            both_correct += 1
        elif m1_correct and not m2_correct:
            model1_correct_model2_wrong += 1
        elif not m1_correct and m2_correct:
            model1_wrong_model2_correct += 1
        else:
            both_wrong += 1

    table = [
        [both_correct, model1_correct_model2_wrong],
        [model1_wrong_model2_correct, both_wrong]
    ]

    print(f"\n{'='*70}")
    print(f"📊 McNemar Test:    {name1} vs {name2}")
    print(f"{'='*70}")
    
    table_df = pd.DataFrame(
        table,
        columns=[f"{name2}_Wrong", f"{name2}_Right"],
        index=[f"{name1}_Right", f"{name1}_Wrong"]
    )
    print("\n2×2 Contingency Table:")
    print(table_df)
    print()
    
    result = mcnemar(table, exact=False, correction=True)

    print(f"Test Statistics:")
    print(f"   Chi-square = {result.statistic:.4f}")
    print(f"   p-value    = {result.pvalue:.6f}")
    print()

    if result.pvalue < 0.05:
        print(f"📌 Result:  Significant difference (p < 0.05)")
        if model1_wrong_model2_correct > model1_correct_model2_wrong:
            winner = name2
            loser = name1
            diff = model1_wrong_model2_correct - model1_correct_model2_wrong
        else: 
            winner = name1
            loser = name2
            diff = model1_correct_model2_wrong - model1_wrong_model2_correct
        print(f"➡️  {winner} significantly outperforms {loser}")
        print(f"   ({winner} correct on {diff} more samples where {loser} failed)")
    else:
        print(f"📌 Result:  No significant difference (p ≥ 0.05)")
        print(f"➡️  {name1} and {name2} perform statistically similarly")
    
    print(f"{'='*70}")
    
    return {
        'comparison': f"{name1} vs {name2}",
        'chi_square': result.statistic,
        'p_value': result.pvalue,
        'significant': result.pvalue < 0.05,
        'model1_only_correct': model1_correct_model2_wrong,
        'model2_only_correct': model1_wrong_model2_correct,
        'both_correct': both_correct,
        'both_wrong': both_wrong,
        'better_model': None if result.pvalue >= 0.05 else (name2 if model1_wrong_model2_correct > model1_correct_model2_wrong else name1)
    }


# ======================================
# 6. RUN COMPARISONS
# ======================================

print("\n" + "="*70)
print("🧪 RUNNING PAIRWISE COMPARISONS")
print("="*70)

results = []

result1 = run_mcnemar_test("KNN", "SVM_Complex", y_knn, y_svm, y_ground_truth)
results.append(result1)

result2 = run_mcnemar_test("RandomForest", "SVM_Complex", y_rf, y_svm, y_ground_truth)
results.append(result2)

result3 = run_mcnemar_test("KNN", "RandomForest", y_knn, y_rf, y_ground_truth)
results.append(result3)


# ======================================
# 7. SUMMARY
# ======================================

print("\n" + "="*70)
print("📋 SUMMARY")
print("="*70)

summary_df = pd.DataFrame(results)
print("\n" + summary_df[['comparison', 'chi_square', 'p_value', 'significant', 'better_model']].to_string(index=False))

summary_path = RESULTS_DIR / "mcnemar_svm_complex_results.csv"
summary_df.to_csv(summary_path, index=False)
print(f"\n✅ Results saved to:  {summary_path}")

print("\n" + "="*70)
print("🏆 FINAL RANKING")
print("="*70)

sorted_models = sorted(accuracies.items(), key=lambda x: x[1], reverse=True)
for rank, (model, acc) in enumerate(sorted_models, 1):
    medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉"
    print(f"{medal} {rank}. {model:<15} {acc:.4f} ({acc*100:.2f}%)")

print("\n" + "="*70)
print("🎉 McNemar Test Analysis Complete!")
print("="*70)
print("\n⚠️  NOTE:")
print(f"   - Comparison on {len(y_ground_truth)} matched samples")
print(f"   - SVM dropped {len(df_test) - len(X_svm_test)} samples")
print("="*70)