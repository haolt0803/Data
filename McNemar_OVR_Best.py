import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from statsmodels.stats.contingency_tables import mcnemar


# === Config ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = Path(BASE_DIR) / "models"
RESULTS_DIR = Path(BASE_DIR) / "training_results"
RESULTS_DIR.mkdir(exist_ok=True)

DATASET_PATH = Path(BASE_DIR) / "gesture_data_09_10_2025.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2

KNN_PATH = MODELS_DIR / "knn_model_42_frac_1.pkl"
RF_PATH = MODELS_DIR / "rf_model_42_frac_1.pkl"
SVM_OVR_PATH = MODELS_DIR / "motion_svm_ovr_best_thresholded.pkl"

LEFT_COLS = [f"left_finger_state_{i}" for i in range(5)]
RIGHT_COLS = [f"right_finger_state_{i}" for i in range(5)]


# Needed for unpickling the ovr object saved inside the dict
class ThresholdedOVR:
    def __init__(self, models: dict, thresholds: dict, classes: list[str], scaler):
        self.models = models
        self.thresholds = thresholds
        self.classes_ = list(classes)
        self.scaler = scaler

    def predict_proba_matrix(self, X):
        P = np.zeros((X.shape[0], len(self.classes_)), dtype=float)
        for j, c in enumerate(self.classes_):
            P[:, j] = self.models[c].predict_proba(X)[:, 1]
        return P

    def predict(self, X):
        P = self.predict_proba_matrix(X)
        adj = np.zeros_like(P)
        for j, c in enumerate(self.classes_):
            adj[:, j] = P[:, j] - float(self.thresholds[c])
        return np.array(self.classes_)[adj.argmax(axis=1)]


def prepare_features_ovr_best(df_input: pd.DataFrame, scaler, delta_weight: float, min_delta_mag: float):
    df = df_input.reset_index(drop=True).copy()

    for col in LEFT_COLS + RIGHT_COLS:
        df[col] = df[col].fillna(0).astype(int)

    dx = df["delta_x"].astype(float).to_numpy()
    dy = df["delta_y"].astype(float).to_numpy()

    delta_mag = np.sqrt(dx**2 + dy**2)
    low_motion = delta_mag < float(min_delta_mag)

    axis_x = (np.abs(dx) >= np.abs(dy)).astype(float)
    axis_y = 1.0 - axis_x

    axis_x[low_motion] = 0.0
    axis_y[low_motion] = 0.0
    dx[low_motion] = 0.0
    dy[low_motion] = 0.0

    dxW = dx * float(delta_weight)
    dyW = dy * float(delta_weight)

    motion_left = (dxW < 0).astype(float) * float(delta_weight)
    motion_right = (dxW > 0).astype(float) * float(delta_weight)
    motion_up = (dyW < 0).astype(float) * float(delta_weight)
    motion_down = (dyW > 0).astype(float) * float(delta_weight)

    finger_feats = df[LEFT_COLS + RIGHT_COLS].values.astype(float)
    motion_feats = np.column_stack(
        [axis_x, axis_y, dxW, dyW, motion_left, motion_right, motion_up, motion_down]
    ).astype(float)

    motion_scaled = scaler.transform(motion_feats)
    X = np.hstack([finger_feats, motion_scaled])

    y = df["pose_label"].values.astype(str)
    return X, y


def run_mcnemar_test(name1, name2, y1, y2, y_true, alpha=0.05):
    a = b = c = d = 0
    for yt, p1, p2 in zip(y_true, y1, y2):
        m1 = (p1 == yt)
        m2 = (p2 == yt)
        if m1 and m2:
            a += 1
        elif m1 and not m2:
            b += 1
        elif (not m1) and m2:
            c += 1
        else:
            d += 1

    table = [[a, b], [c, d]]
    use_exact = (b + c) < 25
    res = mcnemar(table, exact=use_exact, correction=(not use_exact))

    print(f"\n{'='*70}")
    print(f"📊 McNemar Test: {name1} vs {name2}")
    print(f"{'='*70}")
    print("2×2 table [[both_correct, m1_only_correct],[m2_only_correct, both_wrong]]:")
    print(np.array(table))
    print(f"exact={use_exact}")
    print(f"statistic={res.statistic:.4f}")
    print(f"p-value={res.pvalue:.6f}")

    significant = res.pvalue < alpha
    if significant:
        better = name2 if c > b else name1
        print(f"📌 Significant (p < {alpha}). better_model={better} (b={b}, c={c})")
    else:
        better = None
        print(f"📌 Not significant (p ≥ {alpha}).")

    return {
        "comparison": f"{name1} vs {name2}",
        "a_both_correct": a,
        "b_m1_correct_m2_wrong": b,
        "c_m1_wrong_m2_correct": c,
        "d_both_wrong": d,
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "significant": bool(significant),
        "better_model": better,
    }


def main():
    print("=" * 70)
    print("🧪 MCNEMAR TEST - SVM OVR BEST THRESHOLDED vs KNN vs RF")
    print("=" * 70)

    print("\n📦 Loading KNN/RF models (joblib)...")
    knn_model = joblib.load(KNN_PATH)
    rf_model = joblib.load(RF_PATH)
    print("✅ Loaded:")
    print(f"   KNN: {KNN_PATH}")
    print(f"   RF:  {RF_PATH}")

    print("\n📦 Loading SVM OVR-best dict (pickle)...")
    with open(SVM_OVR_PATH, "rb") as f:
        svm_dict = pickle.load(f)

    ovr = svm_dict["ovr"]
    scaler = svm_dict["scaler"]
    delta_weight = float(svm_dict.get("delta_weight", 15.0))
    min_delta_mag = float(svm_dict.get("min_delta_mag", 0.0))
    print("✅ Loaded:")
    print(f"   SVM OVR: {SVM_OVR_PATH}")
    print(f"   delta_weight={delta_weight}, min_delta_mag={min_delta_mag}")

    print("\n📄 Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    _, df_test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["pose_label"], random_state=RANDOM_STATE
    )
    print(f"   Test size: {len(df_test)}")

    # KNN/RF raw features
    X_knn_test = df_test.drop(["pose_label", "instance_id"], axis=1, errors="ignore").reset_index(drop=True)
    y_true = df_test["pose_label"].values.astype(str)

    # SVM features (no-drop)
    X_svm_test, y_svm_truth = prepare_features_ovr_best(
        df_test, scaler=scaler, delta_weight=delta_weight, min_delta_mag=min_delta_mag
    )

    if not np.array_equal(y_true, y_svm_truth):
        print("⚠️ Ground truth mismatch; using y_svm_truth.")
    y_ground = y_svm_truth

    print("\n🔄 Predicting...")
    y_knn = knn_model.predict(X_knn_test)
    y_rf = rf_model.predict(X_knn_test)
    y_svm = ovr.predict(X_svm_test)

    accuracies = {
        "KNN": accuracy_score(y_ground, y_knn),
        "RandomForest": accuracy_score(y_ground, y_rf),
        "SVM_OVR_Best": accuracy_score(y_ground, y_svm),
    }

    print("\n📊 Accuracies:")
    for k, v in accuracies.items():
        print(f"   {k:<15} {v:.4f} ({v*100:.2f}%)")

    print("\n" + "=" * 70)
    print("🧪 RUNNING PAIRWISE COMPARISONS")
    print("=" * 70)

    results = [
        run_mcnemar_test("KNN", "SVM_OVR_Best", y_knn, y_svm, y_ground),
        run_mcnemar_test("RandomForest", "SVM_OVR_Best", y_rf, y_svm, y_ground),
        run_mcnemar_test("KNN", "RandomForest", y_knn, y_rf, y_ground),
    ]

    summary_df = pd.DataFrame(results)
    print("\n" + "=" * 70)
    print("📋 SUMMARY")
    print("=" * 70)
    print(summary_df[["comparison", "statistic", "p_value", "significant", "better_model"]].to_string(index=False))

    out_csv = RESULTS_DIR / "mcnemar_svm_ovr_best_results.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"\n✅ Saved to: {out_csv}")

    # ==========================
    # FINAL RANKING (handle ties)
    # ==========================
    print("\n" + "=" * 70)
    print("🏆 FINAL RANKING")
    print("=" * 70)

    # Sort by accuracy desc
    sorted_models = sorted(accuracies.items(), key=lambda x: x[1], reverse=True)

    # Group ties by rounding to 4 decimals (same as what you print)
    groups = []
    current = []
    current_score = None

    for name, acc in sorted_models:
        acc_key = round(float(acc), 4)
        if current_score is None or acc_key == current_score:
            current.append((name, acc))
            current_score = acc_key
        else:
            groups.append((current_score, current))
            current = [(name, acc)]
            current_score = acc_key

    if current:
        groups.append((current_score, current))

    # Print with medals; ties share the same rank/medal
    medals = {1: "🥇", 2: "🥈", 3: "🥉"}

    rank = 1
    for score_key, items in groups:
        medal = medals.get(rank, f"{rank}.")
        if len(items) == 1:
            name, acc = items[0]
            print(f"{medal} {rank}. {name:<15} {acc:.4f} ({acc*100:.2f}%)")
        else:
            # tie group
            names = ", ".join([n for n, _ in items])
            acc = items[0][1]
            print(f"{medal} {rank}. (tie) {names}  {acc:.4f} ({acc*100:.2f}%)")
        rank += len(items)

    print("\n" + "=" * 70)
    print("RF bytes:", os.path.getsize("models/rf_model_42_frac_1.pkl"))
    print("SVM OVR bytes:", os.path.getsize("models/motion_svm_ovr_best_thresholded.pkl"))
    print("\nDone.")


if __name__ == "__main__":
    main()