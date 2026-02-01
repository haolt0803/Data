
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split, GridSearchCV, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

numbers_extract = 42
frac = 1
draw_chart = True

os.makedirs("figures/rf", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Đọc dữ liệu
df = pd.read_csv('gesture_data_09_10_2025.csv')
#df_sample = df.sample(frac=frac, random_state=42)  # Shuffle toàn bộ dữ liệu
X = df.drop(['pose_label', 'instance_id'], axis=1)
y = df['pose_label']

# Chia dữ liệu
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# Xây dựng pipeline chuẩn hóa + RF (không dùng PCA)
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestClassifier(random_state=42))
])

# Grid Search để tìm hyperparameters (bỏ pca)

param_grid = {
    'rf__n_estimators': [100, 200],
    'rf__max_depth': [30, 50, -1],  # -1 nghĩa là không giới hạn
    'rf__min_samples_split': [2, 5],
    'rf__min_samples_leaf': [1, 2],
    'rf__max_features': ['sqrt', 'log2', None]
}

# param_grid = {
#     "rf__n_estimators": [200],
#     "rf__max_depth": [30],
#     "rf__min_samples_split": [2],
#     "rf__min_samples_leaf": [1],
#     "rf__max_features": [None]
# }

grid_search = GridSearchCV(pipe, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)

# Mô hình tốt nhất
best_model = grid_search.best_estimator_
print("Best Pipeline Model:", best_model)
print("\nBest Hyperparameters:", grid_search.best_params_)
print("\nBest Cross-Validation Accuracy:", grid_search.best_score_)

y_pred = best_model.predict(X_test)
report = classification_report(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)

print("\nClassification Report:")
print(report)
print("Accuracy:", accuracy)

# Ghi vào file
with open("figures/rf/" + str(numbers_extract) + "_frac_" + str(frac) + "_classification_report.txt", "w",
          encoding="utf-8") as f:
    f.write("Classification Report:\n")
    f.write(report)
    f.write("\nAccuracy: {:.4f}\n".format(accuracy))

# Lưu mô hình
joblib.dump(best_model, 'models/rf_model_' + str(numbers_extract) + '_frac_' + str(frac) + '.pkl')
print("\n✅ Mô hình RF tốt nhất đã lưu vào")

if draw_chart:
    # Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=np.unique(y), yticklabels=np.unique(y))
    plt.title("Confusion Matrix (Random Forest + Scaling)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("figures/rf/" + str(numbers_extract) + "_frac_" + str(frac) + "_confusion_matrix.png")
    plt.show()

    # Feature Importance (trực tiếp từ đặc trưng gốc)
    importances = best_model.named_steps['rf'].feature_importances_
    indices = np.argsort(importances)[-10:][::-1]
    feature_names = X.columns[indices]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[indices], y=feature_names)
    plt.title("Top 10 Feature Importances (Original Features)")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig("figures/rf/" + str(numbers_extract) + "_frac_" + str(frac) + "_top_10_feature_importances.png")
    plt.show()

    # Learning Curve
    train_sizes, train_scores, test_scores = learning_curve(
        best_model, X, y, cv=5, scoring='accuracy', n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 5)
    )
    train_mean = np.mean(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)

    plt.figure(figsize=(8, 6))
    plt.plot(train_sizes, train_mean, 'o-', label='Training Accuracy')
    plt.plot(train_sizes, test_mean, 'o-', label='Validation Accuracy')
    plt.title("Learning Curve (Random Forest + Scaling)")
    plt.xlabel("Training Set Size")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig("figures/rf/" + str(numbers_extract) + "_frac_" + str(frac) + "_learning_curve.png")
    plt.show()
