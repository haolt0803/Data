import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split, GridSearchCV, learning_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import os
numbers_extract = 42
frac = 1
draw_chart = True

os.makedirs("figures/knn", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Bước 1: Đọc và chuẩn bị dữ liệu
df = pd.read_csv('gesture_data_09_10_2025.csv' )
#df_sample = df.sample(frac=frac, random_state=42)  # Shuffle dữ liệu
X = df.drop(['pose_label', 'instance_id'], axis=1)
y = df['pose_label']

# Bước 2: Chia train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Bước 3: Xây dựng Pipeline gồm StandardScaler + PCA + KNN
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA()),  # PCA không giới hạn n_components trước, để phân tích phương sai tích lũy
    ('knn', KNeighborsClassifier())
])

# GridSearchCV để tìm k tốt nhất
param_grid = {
    'pca__n_components': [0.90, 0.95, 0.99],   # Giữ lại 90%, 95%, 99% phương sai
    # 'knn__n_neighbors': [5]  # list(range(1, 16))
    'knn__n_neighbors': list(range(1, 16))
}
grid_search = GridSearchCV(pipe, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)

# Bước 4: In kết quả Grid Search
best_model = grid_search.best_estimator_
print("Best Pipeline Model:", best_model)
print("\nBest Hyperparameters:", grid_search.best_params_)
print("\nBest Cross-Validation Accuracy:", grid_search.best_score_)

# Xem toàn bộ kết quả
results_df = pd.DataFrame(grid_search.cv_results_)
print("\nAll results:")
print(results_df[['params', 'mean_test_score', 'rank_test_score']])

# Bước 5: Đánh giá mô hình trên tập test
y_pred = best_model.predict(X_test)
report = classification_report(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)

print("\nClassification Report:")
print(report)
print("Accuracy:", accuracy)

# Ghi vào file
with open("figures/knn/" + str(numbers_extract) + "_frac_" + str(frac) + "_classification_report.txt", "w",
          encoding="utf-8") as f:
    f.write("Classification Report:\n")
    f.write(report)
    f.write("\nAccuracy: {:.4f}\n".format(accuracy))

# Bước 6: Lưu mô hình
joblib.dump(best_model, 'models/knn_model_' + str(numbers_extract) + '_frac_' + str(frac) + '.pkl')
print("\n✅ Mô hình KNN tốt nhất đã lưu vào")

# ========================================
# 📊 VẼ BIỂU ĐỒ
# ========================================
if draw_chart:
    print("\n📊 Đang tạo biểu đồ...")
    
    # 1️⃣ Biểu đồ:  Accuracy vs n_neighbors
    print("   [1/4] Vẽ Accuracy vs k...")
    plt.figure(figsize=(10, 6))
    
    # ✅ SỬA LỖI: Group by k và tính mean (vì mỗi k có 3 PCA values)
    neighbor_results = results_df.groupby('param_knn__n_neighbors')['mean_test_score'].mean().sort_index()
    
    plt.plot(neighbor_results.index, neighbor_results.values, 
             marker='o', linestyle='--', color='blue', linewidth=2, markersize=8)
    plt.xlabel("Number of Neighbors (k)", fontsize=12)
    plt.ylabel("Mean Accuracy (CV)", fontsize=12)
    plt.title("KNN Hyperparameter Tuning: Accuracy vs k", fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xticks(neighbor_results.index)
    
    # Highlight best k
    best_k = grid_search.best_params_['knn__n_neighbors']
    best_acc = neighbor_results[best_k]
    plt.scatter([best_k], [best_acc], color='red', s=200, zorder=5, 
                label=f'Best k={best_k} (acc={best_acc:.4f})')
    plt.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig(f"figures/knn/{numbers_extract}_frac_{frac}_accuracy_n_neighbors.png", dpi=150)
    print(f"       ✅ Saved: figures/knn/{numbers_extract}_frac_{frac}_accuracy_n_neighbors.png")
    plt.close()

    # 2️⃣ Confusion Matrix
    print("   [2/4] Vẽ Confusion Matrix...")
    plt.figure(figsize=(12, 10))
    cm = confusion_matrix(y_test, y_pred)
    
    # Sắp xếp labels
    labels = sorted(np.unique(y))
    cm_ordered = confusion_matrix(y_test, y_pred, labels=labels)
    
    sns.heatmap(cm_ordered, annot=True, fmt="d", cmap="Blues", 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'}, linewidths=0.5)
    plt.title(f"Confusion Matrix (KNN + PCA)\nTest Accuracy: {accuracy:.2%}", 
              fontsize=14, fontweight='bold')
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"figures/knn/{numbers_extract}_frac_{frac}_confusion_matrix.png", dpi=150)
    print(f"       ✅ Saved:  figures/knn/{numbers_extract}_frac_{frac}_confusion_matrix.png")
    plt.close()

    # 3️⃣ Learning Curve
    print("   [3/4] Vẽ Learning Curve (có thể mất 1-2 phút)...")
    train_sizes, train_scores, test_scores = learning_curve(
        best_model, X, y, cv=5, scoring='accuracy', 
        train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1, random_state=42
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
    
    plt.title("Learning Curve (KNN + PCA)", fontsize=14, fontweight='bold')
    plt.xlabel("Training Set Size", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"figures/knn/{numbers_extract}_frac_{frac}_learning_curve.png", dpi=150)
    print(f"       ✅ Saved: figures/knn/{numbers_extract}_frac_{frac}_learning_curve.png")
    plt.close()

    # 4️⃣ PCA Explained Variance
    print("   [4/4] Vẽ PCA Variance...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    pca_full = PCA().fit(X_scaled)
    explained_var = np.cumsum(pca_full.explained_variance_ratio_)

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(explained_var) + 1), explained_var, 
             marker='o', linestyle='--', color='green', linewidth=2, markersize=6)
    
    # Thêm threshold lines
    plt.axhline(y=0.90, color='orange', linestyle=':', linewidth=2, label='90% variance')
    plt.axhline(y=0.95, color='red', linestyle=':', linewidth=2, label='95% variance')
    plt.axhline(y=0.99, color='purple', linestyle=':', linewidth=2, label='99% variance')
    
    # Highlight best PCA
    best_pca = grid_search.best_params_['pca__n_components']
    best_n_components = best_model.named_steps['pca']. n_components_
    plt. scatter([best_n_components], [best_pca], color='red', s=200, zorder=5,
                label=f'Best:  {best_n_components} components ({best_pca*100:.0f}%)')
    
    plt.title("Cumulative Explained Variance by PCA", 
              fontsize=14, fontweight='bold')
    plt.xlabel("Number of Principal Components", fontsize=12)
    plt.ylabel("Cumulative Explained Variance", fontsize=12)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"figures/knn/{numbers_extract}_frac_{frac}_explained_variance_ratio.png", dpi=150)
    print(f"       ✅ Saved: figures/knn/{numbers_extract}_frac_{frac}_explained_variance_ratio. png")
    plt.close()
    
    print(f"\n✅ Tất cả 4 biểu đồ đã được lưu vào: figures/knn/")
