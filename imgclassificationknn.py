# =============================================================================
#  Image Classification using K-Nearest Neighbours (KNN)
#  Author : Kanishk Shukla | GitHub: 21sauvage
#  Dataset: Digits Dataset (sklearn built-in) — 8x8 grayscale digit images
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.preprocessing import StandardScaler

# ── 1. LOAD DATA ──────────────────────────────────────────────────────────────
print("=" * 60)
print("  Image Classification using K-Nearest Neighbours (KNN)")
print("=" * 60)

digits = load_digits()
X, y = digits.data, digits.target

print(f"\nDataset shape  : {X.shape}  (samples x features)")
print(f"Image shape    : 8 x 8 pixels")
print(f"Classes        : {digits.target_names}  (digits 0–9)")
print(f"Total samples  : {len(X)}")

# ── 2. VISUALISE SAMPLE IMAGES ────────────────────────────────────────────────
fig, axes = plt.subplots(2, 10, figsize=(16, 4))
fig.suptitle("Sample Images from the Digits Dataset", fontsize=13, fontweight="bold")
for i, ax in enumerate(axes.flat):
    ax.imshow(digits.images[i], cmap="gray_r")
    ax.set_title(f"Label: {digits.target[i]}", fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.savefig("sample_images.png", dpi=150)
plt.show()
print("[Saved] sample_images.png")

# ── 3. PREPARE DATA ───────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n[Split] Train: {len(X_train)} | Test: {len(X_test)}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 4. TUNE K — FIND BEST NUMBER OF NEIGHBOURS ───────────────────────────────
print("\n[Tuning] Testing different values of K ...")
k_range  = range(1, 21)
k_scores = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_sc, y_train)
    score = accuracy_score(y_test, knn.predict(X_test_sc))
    k_scores.append(score)
    print(f"  K={k:2d}  Accuracy={score:.4f}")

best_k     = k_range[np.argmax(k_scores)]
best_score = max(k_scores)
print(f"\n[Best] K = {best_k}  |  Accuracy = {best_score:.4f}")

# Plot K vs Accuracy
plt.figure(figsize=(9, 5))
plt.plot(k_range, k_scores, marker="o", color="steelblue", linewidth=2)
plt.axvline(best_k, color="red", linestyle="--", label=f"Best K={best_k}")
plt.xlabel("Number of Neighbours (K)", fontsize=12)
plt.ylabel("Test Accuracy", fontsize=12)
plt.title("KNN: Accuracy vs Number of Neighbours", fontsize=13)
plt.xticks(k_range)
plt.legend()
plt.tight_layout()
plt.savefig("k_vs_accuracy.png", dpi=150)
plt.show()
print("[Saved] k_vs_accuracy.png")

# ── 5. FINAL MODEL WITH BEST K ────────────────────────────────────────────────
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train_sc, y_train)
y_pred = model.predict(X_test_sc)

# ── 6. EVALUATE ───────────────────────────────────────────────────────────────
print("\n" + "=" * 40)
print("  Final Model Evaluation")
print("=" * 40)
print(f"  Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("=" * 40)
print("\n[Classification Report]\n")
print(classification_report(y_test, y_pred, target_names=[str(c) for c in digits.target_names]))

# ── 7. CONFUSION MATRIX ───────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(9, 7))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=digits.target_names)
disp.plot(cmap="Blues", ax=ax, colorbar=False)
ax.set_title(f"Confusion Matrix  (K={best_k})", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("[Saved] confusion_matrix.png")

# ── 8. VISUALISE PREDICTIONS ──────────────────────────────────────────────────
fig, axes = plt.subplots(2, 10, figsize=(16, 4))
fig.suptitle("KNN Predictions on Test Images", fontsize=13, fontweight="bold")
X_test_orig = X_test.reshape(-1, 8, 8)
for i, ax in enumerate(axes.flat):
    ax.imshow(X_test_orig[i], cmap="gray_r")
    color = "green" if y_pred[i] == y_test[i] else "red"
    ax.set_title(f"P:{y_pred[i]} T:{y_test[i]}", fontsize=8, color=color)
    ax.axis("off")
plt.tight_layout()
plt.savefig("predictions.png", dpi=150)
plt.show()
print("[Saved] predictions.png  (green=correct, red=wrong)")

print("\n[Done] KNN Image Classification complete!")
