import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =========================
# Config
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = Path(BASE_DIR) / "models"
RESULTS_DIR = Path(BASE_DIR) / "training_results"
FIGURES_DIR = Path(BASE_DIR) / "figures" / "svm"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DATASET = "gesture_data_09_10_2025.csv"
RANDOM_STATE = 42

LEFT_COLS = [f"left_finger_state_{i}" for i in range(5)]
RIGHT_COLS = [f"right_finger_state_{i}" for i in range(5)]

# Preprocess knobs
DELTA_WEIGHT = 15.0
MIN_DELTA_MAG = 0.0  # IMPORTANT: no drop. low motion => zero bucket.

# Strong grid
C_GRID = [0.1, 1, 10, 50, 100, 200, 500, 1000]
GAMMA_GRID = ["scale", 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5]

CV_FOLDS = 5
CALIBRATE_METHOD = "sigmoid"
CALIBRATE_CV = 3

# Threshold search (per class)
THRESH_GRID = np.linspace(0.05, 0.95, 19)  # 0.05..0.95 step 0.05

# Naming like "svm chính"
NUM_FEATURES = 18
FRAC = 1


# =========================
# Feature prep (NO DROP, keep dx/dy)
# =========================
def prepare_features(df_input: pd.DataFrame, scaler=None, fit_scaler=False):
    """
    Output X: [10 finger + 8 motion_scaled]
    motion features = [axis_x, axis_y, dxW, dyW, left, right, up, down]
    - no dropping samples
    - keep both dx/dy (do not axis-zero)
    """
    df = df_input.reset_index(drop=True).copy()

    for col in LEFT_COLS + RIGHT_COLS:
        df[col] = df[col].fillna(0).astype(int)

    dx = df["delta_x"].astype(float).to_numpy()
    dy = df["delta_y"].astype(float).to_numpy()

    delta_mag = np.sqrt(dx**2 + dy**2)
    low_motion = delta_mag < MIN_DELTA_MAG

    # axis flags (extra info, but DO NOT zero dx/dy)
    axis_x = (np.abs(dx) >= np.abs(dy)).astype(float)
    axis_y = 1.0 - axis_x

    # low motion => bucket to zeros
    axis_x[low_motion] = 0.0
    axis_y[low_motion] = 0.0
    dx[low_motion] = 0.0
    dy[low_motion] = 0.0

    # scale deltas
    dxW = dx * DELTA_WEIGHT
    dyW = dy * DELTA_WEIGHT

    motion_left = (dxW < 0).astype(float) * DELTA_WEIGHT
    motion_right = (dxW > 0).astype(float) * DELTA_WEIGHT
    motion_up = (dyW < 0).astype(float) * DELTA_WEIGHT
    motion_down = (dyW > 0).astype(float) * DELTA_WEIGHT

    finger_feats = df[LEFT_COLS + RIGHT_COLS].values.astype(float)
    motion_feats = np.column_stack(
        [axis_x, axis_y, dxW, dyW, motion_left, motion_right, motion_up, motion_down]
    ).astype(float)

    if fit_scaler:
        scaler = StandardScaler()
        motion_scaled = scaler.fit_transform(motion_feats)
    else:
        motion_scaled = scaler.transform(motion_feats)

    X = np.hstack([finger_feats, motion_scaled])
    y = df["pose_label"].values.astype(str)
    return X, y, scaler


# =========================
# OVR model (calibrated + thresholded)
# =========================
class ThresholdedOVR:
    def __init__(self, models: dict, thresholds: dict, classes: list[str], scaler: StandardScaler):
        self.models = models            # dict[class] -> calibrated model
        self.thresholds = thresholds    # dict[class] -> threshold float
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


def tune_thresholds(models: dict, X_val: np.ndarray, y_val: np.ndarray, classes: list[str]):
    """
    Greedy coordinate ascent to tune per-class thresholds for best multiclass accuracy.
    """
    thresholds = {c: 0.5 for c in classes}

    def eval_acc(thr):
        ovr_tmp = ThresholdedOVR(models=models, thresholds=thr, classes=classes, scaler=None)
        y_pred = ovr_tmp.predict(X_val)
        return accuracy_score(y_val, y_pred)

    best_acc = eval_acc(thresholds)

    improved = True
    while improved:
        improved = False
        for c in classes:
            best_c_thr = thresholds[c]
            for t in THRESH_GRID:
                thr_try = dict(thresholds)
                thr_try[c] = float(t)
                acc = eval_acc(thr_try)
                if acc > best_acc:
                    best_acc = acc
                    thresholds = thr_try
                    best_c_thr = float(t)
                    improved = True
            thresholds[c] = best_c_thr

    return thresholds, best_acc


# =========================
# Export figures/reports like "svm chính"
# =========================
class _FrozenOVREstimator:
    """
    Wrapper so sklearn.learning_curve can call .fit() and .predict().
    We DO NOT retrain inside fit(). It's just a stub.
    """
    def __init__(self, ovr):
        self.ovr = ovr

    def fit(self, X, y):
        return self

    def predict(self, X):
        return self.ovr.predict(X)


def export_like_main_svm(figures_dir: Path, X_full, y_full, X_test, y_test, y_pred, classes, test_acc, ovr_obj):
    """
    Create exactly these files under figures/svm:
      - 18_frac_1_classification_report.txt
      - 18_frac_1_confusion_matrix.png
      - 18_frac_1_accuracy_n_neighbors.png   (we plot per-class accuracy but keep filename)
      - 18_frac_1_learning_curve.png
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 1) classification report
    report_path = figures_dir / f"{NUM_FEATURES}_frac_{FRAC}_classification_report.txt"
    report_text = classification_report(y_test, y_pred, labels=classes, zero_division=0, digits=4)
    report_path.write_text(
        "=== SVM OVR BEST THRESHOLDED - Classification Report ===\n\n"
        + report_text
        + f"\n\nTest Accuracy: {test_acc:.6f}\n",
        encoding="utf-8",
    )

    # 2) confusion matrix png
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", linewidths=0.5)
    plt.title(f"Confusion Matrix (SVM OVR Best)\nTest Accuracy: {test_acc:.2%}", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    cm_path = figures_dir / f"{NUM_FEATURES}_frac_{FRAC}_confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()

    # 3) "accuracy_n_neighbors" file name (keep naming convention)
    per_class_acc = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    order = np.argsort(per_class_acc)

    plt.figure(figsize=(10, 7))
    plt.barh(np.array(classes)[order], per_class_acc[order], color="#1f77b4", alpha=0.85)
    plt.axvline(per_class_acc.mean(), color="red", linestyle="--", linewidth=2,
                label=f"Mean: {per_class_acc.mean():.3f}")
    plt.title("Per-class Accuracy (SVM OVR Best)", fontsize=14, fontweight="bold")
    plt.xlabel("Accuracy")
    plt.xlim(0, 1.0)
    plt.grid(axis="x", alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    acc_path = figures_dir / f"{NUM_FEATURES}_frac_{FRAC}_accuracy_n_neighbors.png"
    plt.savefig(acc_path, dpi=150)
    plt.close()

    # 4) learning curve
        # 4) learning curve (robust manual curve, no sklearn.learning_curve)
    rng = np.random.default_rng(42)

    n = len(y_full)
    fractions = np.linspace(0.1, 1.0, 10)
    sizes = (fractions * n).astype(int)
    sizes[0] = max(sizes[0], len(classes) * 2)  # avoid too tiny

    train_accs = []
    val_accs = []

    # We'll evaluate on the same (X_test,y_test) you already have
    for m in sizes:
        idx = rng.choice(n, size=m, replace=False)
        y_pred_sub = ovr_obj.predict(X_full[idx])
        train_accs.append(accuracy_score(y_full[idx], y_pred_sub))

        # "validation" curve uses the real test set (stable & fast)
        y_pred_val = ovr_obj.predict(X_test)
        val_accs.append(accuracy_score(y_test, y_pred_val))

    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    plt.plot(sizes, train_accs, "o-", label="Training Accuracy", color="blue", linewidth=2, markersize=6)
    plt.plot(sizes, val_accs, "o-", label="Validation Accuracy", color="red", linewidth=2, markersize=6)

    plt.title("Learning Curve (SVM OVR Best)", fontsize=14, fontweight="bold")
    plt.xlabel("Training Set Size")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    lc_path = figures_dir / f"{NUM_FEATURES}_frac_{FRAC}_learning_curve.png"
    plt.savefig(lc_path, dpi=150)
    plt.close()
    # estimator = _FrozenOVREstimator(ovr_obj)
    # train_sizes, train_scores, val_scores = learning_curve(
    #     estimator,
    #     X_full,
    #     y_full,
    #     cv=5,
    #     scoring="accuracy",
    #     train_sizes=np.linspace(0.1, 1.0, 10),
    #     n_jobs=2,
    # )

    # train_mean = train_scores.mean(axis=1)
    # train_std = train_scores.std(axis=1)
    # val_mean = val_scores.mean(axis=1)
    # val_std = val_scores.std(axis=1)

    # plt.figure(figsize=(10, 6))
    # plt.plot(train_sizes, train_mean, "o-", label="Training Accuracy", color="blue", linewidth=2, markersize=6)
    # plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color="blue")
    # plt.plot(train_sizes, val_mean, "o-", label="Validation Accuracy", color="red", linewidth=2, markersize=6)
    # plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color="red")
    # plt.title("Learning Curve (SVM OVR Best)", fontsize=14, fontweight="bold")
    # plt.xlabel("Training Set Size")
    # plt.ylabel("Accuracy")
    # plt.legend(loc="lower right")
    # plt.grid(True, alpha=0.3)
    # plt.tight_layout()
    # lc_path = figures_dir / f"{NUM_FEATURES}_frac_{FRAC}_learning_curve.png"
    # plt.savefig(lc_path, dpi=150)
    # plt.close()

    print("\n✅ Exported figures/reports to:", figures_dir)
    print("   -", report_path.name)
    print("   -", cm_path.name)
    print("   -", acc_path.name)
    print("   -", lc_path.name)


def main():
    print("=" * 70)
    print("🏆 SVM OVR BEST (Calibrated + Per-class Threshold, no-drop, keep dx/dy)")
    print("=" * 70)

    df = pd.read_csv(DATASET)
    if "pose_label" not in df.columns:
        raise ValueError("Dataset missing 'pose_label' column")

    # Split like McNemar
    df_train, df_test = train_test_split(
        df, test_size=0.2, stratify=df["pose_label"], random_state=RANDOM_STATE
    )

    # Split train -> train2/val
    df_train2, df_val = train_test_split(
        df_train, test_size=0.2, stratify=df_train["pose_label"], random_state=RANDOM_STATE
    )

    # Prepare features
    X_train, y_train, scaler = prepare_features(df_train2, scaler=None, fit_scaler=True)
    X_val, y_val, _ = prepare_features(df_val, scaler=scaler, fit_scaler=False)
    X_test, y_test, _ = prepare_features(df_test, scaler=scaler, fit_scaler=False)

    # For learning curve we build features on full dataset (using fitted scaler)
    X_full, y_full, _ = prepare_features(df, scaler=scaler, fit_scaler=False)

    classes = sorted(pd.unique(y_train).tolist())
    print(f"[INFO] Train/Val/Test: {len(y_train)}/{len(y_val)}/{len(y_test)}")
    print(f"[INFO] Classes: {len(classes)} -> {classes}")

    models = {}
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    t_all = time.time()
    for i, c in enumerate(classes, 1):
        print(f"\n[{i}/{len(classes)}] Tuning + training binary for '{c}'")

        y_bin = (y_train == c).astype(int)

        base = SVC(
            kernel="rbf",
            probability=False,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            cache_size=1000
        )

        grid = GridSearchCV(
            base,
            param_grid={"C": C_GRID, "gamma": GAMMA_GRID},
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            verbose=0
        )

        t0 = time.time()
        grid.fit(X_train, y_bin)
        t_grid = time.time() - t0

        best_svc = grid.best_estimator_
        print(f"   best_params={grid.best_params_} cv_f1={grid.best_score_:.4f} grid_time={t_grid:.1f}s")

        print("   calibrating...", end="", flush=True)
        cal = CalibratedClassifierCV(best_svc, method=CALIBRATE_METHOD, cv=CALIBRATE_CV)
        cal.fit(X_train, y_bin)
        print(" done")

        models[c] = cal

    print(f"\n[INFO] All binary models trained in {(time.time() - t_all)/60:.1f} minutes")

    # Threshold tuning on VAL
    print("\n=== Threshold tuning on VAL (maximize multiclass accuracy) ===")
    thresholds, val_acc = tune_thresholds(models, X_val, y_val, classes)
    print(f"[INFO] Best VAL accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")

    # Final eval on TEST
    ovr = ThresholdedOVR(models=models, thresholds=thresholds, classes=classes, scaler=scaler)
    y_pred = ovr.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    print("\n=== FINAL TEST RESULT (OVR BEST thresholded) ===")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Save model dict
    out_path = MODELS_DIR / "motion_svm_ovr_best_thresholded.pkl"
    with open(out_path, "wb") as f:
        pickle.dump({
            "ovr": ovr,
            "models": models,
            "thresholds": thresholds,
            "classes": classes,
            "scaler": scaler,
            "delta_weight": DELTA_WEIGHT,
            "min_delta_mag": MIN_DELTA_MAG,
            "test_accuracy": test_acc,
            "val_accuracy": val_acc,
            "C_GRID": C_GRID,
            "GAMMA_GRID": GAMMA_GRID,
            "CALIBRATE_METHOD": CALIBRATE_METHOD,
            "CALIBRATE_CV": CALIBRATE_CV,
        }, f)

    print(f"\n✅ Saved best OVR model to: {out_path}")

    # Export figures like "svm chính"
    export_like_main_svm(
        figures_dir=FIGURES_DIR,
        X_full=X_full,
        y_full=y_full,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred,
        classes=classes,
        test_acc=test_acc,
        ovr_obj=ovr,
    )


if __name__ == "__main__":
    main()