"""
Experiment 06: Given sample points in N-dimensional feature space, fit a hyperplane using Linear Regression and calculate Sum of Residual Errors.
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def main():
    print("="*60)
    print("EXPERIMENT 06: LINEAR REGRESSION HYPERPLANE FITTING & SSR")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    X_features = df[['X1', 'X2', 'X3']].values
    Y_target = df['Y'].values
    n_samples, n_features = X_features.shape

    print(f"Dataset Size: {n_samples} samples across {n_features}-Dimensional feature space")

    # 1. Closed-Form Normal Equation Solution: theta = (X_b^T * X_b)^(-1) * X_b^T * Y
    X_b = np.c_[np.ones((n_samples, 1)), X_features]  # Add bias column
    theta_best = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(Y_target)

    intercept_normal = theta_best[0]
    coefficients_normal = theta_best[1:]

    print("\n--- 1. Normal Equation Coefficients ---")
    print(f"Intercept (theta_0): {intercept_normal:.4f}")
    print(f"Coefficients (theta_1..N): {coefficients_normal}")

    # Predictions and Sum of Squared Residuals (SSR)
    Y_pred_normal = X_b.dot(theta_best)
    residuals_normal = Y_target - Y_pred_normal
    ssr_normal = np.sum(residuals_normal**2)
    rmse_normal = np.sqrt(np.mean(residuals_normal**2))

    print(f"Sum of Squared Residual Errors (SSR): {ssr_normal:.4f}")
    print(f"Root Mean Squared Error (RMSE):        {rmse_normal:.4f}")

    # 2. Scikit-Learn Verification
    print("\n--- 2. Scikit-Learn LinearRegression Verification ---")
    model = LinearRegression()
    model.fit(X_features, Y_target)
    Y_pred_sk = model.predict(X_features)

    ssr_sk = np.sum((Y_target - Y_pred_sk)**2)
    r2_score = model.score(X_features, Y_target)

    print(f"Scikit-Learn Intercept:    {model.intercept_:.4f}")
    print(f"Scikit-Learn Coefficients: {model.coef_}")
    print(f"Scikit-Learn SSR:          {ssr_sk:.4f}")
    print(f"R-squared Score (R^2):      {r2_score:.4f}")

    print("\nExperiment 06 executed successfully!")

if __name__ == "__main__":
    main()
