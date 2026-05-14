# =============================================================================
#  House Price Prediction using Linear Regression
#  Author : Kanishk Shukla | GitHub: 21sauvage
#  Dataset: California Housing (sklearn built-in)
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ── 1. LOAD DATA ──────────────────────────────────────────────────────────────
print("=" * 60)
print("  House Price Prediction using Linear Regression")
print("=" * 60)

data = fetch_california_housing(as_frame=True)
df = data.frame
print(f"\nDataset shape: {df.shape}")
print(f"\nFeatures: {list(data.feature_names)}")
print(f"\nFirst 5 rows:\n{df.head()}")

# ── 2. EXPLORATORY DATA ANALYSIS ──────────────────────────────────────────────
print("\n[EDA] Basic statistics:")
print(df.describe())

print("\n[EDA] Missing values:", df.isnull().sum().sum())

# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.show()
print("[Saved] correlation_heatmap.png")

# Distribution of target
plt.figure(figsize=(8, 5))
sns.histplot(df["MedHouseVal"], bins=50, kde=True, color="steelblue")
plt.title("Distribution of House Prices (Median Value)", fontsize=13)
plt.xlabel("Median House Value ($100,000s)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("target_distribution.png", dpi=150)
plt.show()
print("[Saved] target_distribution.png")

# ── 3. PREPARE DATA ───────────────────────────────────────────────────────────
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n[Split] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 4. TRAIN MODEL ────────────────────────────────────────────────────────────
model = LinearRegression()
model.fit(X_train_scaled, y_train)
print("\n[Model] Linear Regression trained successfully.")

# Feature coefficients
coef_df = pd.DataFrame({
    "Feature": data.feature_names,
    "Coefficient": model.coef_
}).sort_values("Coefficient", ascending=False)
print("\n[Coefficients]\n", coef_df.to_string(index=False))

# ── 5. EVALUATE ───────────────────────────────────────────────────────────────
y_pred = model.predict(X_test_scaled)

mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print("\n" + "=" * 40)
print("  Model Evaluation")
print("=" * 40)
print(f"  R² Score  : {r2:.4f}")
print(f"  RMSE      : {rmse:.4f}")
print(f"  MAE       : {mae:.4f}")
print("=" * 40)

# ── 6. VISUALISE RESULTS ─────────────────────────────────────────────────────
# Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.4, color="steelblue", edgecolors="none")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         "r--", linewidth=2, label="Perfect prediction")
plt.xlabel("Actual Price", fontsize=12)
plt.ylabel("Predicted Price", fontsize=12)
plt.title(f"Actual vs Predicted House Prices  (R² = {r2:.3f})", fontsize=13)
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.show()
print("[Saved] actual_vs_predicted.png")

# Residuals
residuals = y_test - y_pred
plt.figure(figsize=(8, 5))
sns.histplot(residuals, bins=50, kde=True, color="coral")
plt.axvline(0, color="black", linestyle="--")
plt.title("Residual Distribution", fontsize=13)
plt.xlabel("Residual (Actual - Predicted)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("residuals.png", dpi=150)
plt.show()
print("[Saved] residuals.png")

print("\n[Done] House Price Prediction complete!")
