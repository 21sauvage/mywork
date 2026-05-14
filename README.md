# 🏠 House Price Prediction using Linear Regression

A machine learning project that predicts California house prices using Linear Regression.

## 📌 Overview

This project demonstrates a complete ML workflow — from data loading and EDA to model training, evaluation, and visualization — using the California Housing dataset built into scikit-learn.

## 🧠 Concepts Covered

- Exploratory Data Analysis (EDA)
- Feature correlation analysis
- Data preprocessing & StandardScaler
- Linear Regression modelling
- Model evaluation (R², RMSE, MAE)
- Visualization of predictions and residuals

## 📊 Dataset

**California Housing Dataset** (from `sklearn.datasets`)
- 20,640 samples | 8 features
- Target: Median house value (in $100,000s)

| Feature | Description |
|---------|-------------|
| MedInc | Median income in block group |
| HouseAge | Median house age |
| AveRooms | Average number of rooms |
| AveBedrms | Average number of bedrooms |
| Population | Block group population |
| AveOccup | Average house occupancy |
| Latitude | Block group latitude |
| Longitude | Block group longitude |

## 🚀 How to Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
python house_price_prediction.py
```

## 📈 Output

- `correlation_heatmap.png` — Feature correlation matrix
- `target_distribution.png` — Distribution of house prices
- `actual_vs_predicted.png` — Scatter plot of predictions vs ground truth
- `residuals.png` — Residual distribution

## 🛠️ Tech Stack

`Python` · `scikit-learn` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn`

---
*Author: Kanishk Shukla | [GitHub](https://github.com/21sauvage) | [LinkedIn](https://www.linkedin.com/in/kanishk-shukla-578550312)*
