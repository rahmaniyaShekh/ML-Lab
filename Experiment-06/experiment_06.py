"""
Experiment 06: Given sample points in N-dimensional feature space, fit a hyperplane using Linear Regression and calculate Sum of Residual Errors.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


def main():
    print("=" * 60)
    print("EXPERIMENT 06: LINEAR REGRESSION HYPERPLANE FITTING & SSR")
    print("=" * 60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    X_features = df[["X1", "X2", "X3"]].values
    Y_target = df["Y"].values
    n_samples, n_features = X_features.shape

    print(
        f"Dataset Size: {n_samples} samples across {n_features}-Dimensional feature space"
    )

    # 1. Closed-Form Normal Equation Solution: theta = (X_b^T * X_b)^(-1) * X_b^T * Y
    X_b = np.c_[np.ones((n_samples, 1)), X_features]
    theta_best = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(Y_target)

    intercept_normal = theta_best[0]
    coefficients_normal = theta_best[1:]

    print("\n--- 1. Normal Equation Coefficients ---")
    print(f"Intercept (theta_0): {intercept_normal:.4f}")
    print(f"Coefficients (theta_1..N): {coefficients_normal}")

    Y_pred = X_b.dot(theta_best)
    residuals = Y_target - Y_pred
    ssr = np.sum(residuals**2)
    rmse = np.sqrt(np.mean(residuals**2))

    print(f"Sum of Squared Residual Errors (SSR): {ssr:.4f}")
    print(f"Root Mean Squared Error (RMSE):        {rmse:.4f}")

    # 2. Scikit-Learn Verification
    print("\n--- 2. Scikit-Learn LinearRegression Verification ---")
    model = LinearRegression()
    model.fit(X_features, Y_target)
    Y_pred_sk = model.predict(X_features)

    ssr_sk = np.sum((Y_target - Y_pred_sk) ** 2)
    r2_score = model.score(X_features, Y_target)

    print(f"Scikit-Learn Intercept:    {model.intercept_:.4f}")
    print(f"Scikit-Learn Coefficients: {model.coef_}")
    print(f"Scikit-Learn SSR:          {ssr_sk:.4f}")
    print(f"R-squared Score (R^2):     {r2_score:.4f}")

    # Plot Actual vs Predicted Values & Residuals
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.scatter(Y_target, Y_pred, color="green", edgecolor="k", s=70)
    plt.plot(
        [min(Y_target), max(Y_target)],
        [min(Y_target), max(Y_target)],
        "r--",
        label="Perfect Fit Line",
    )
    plt.xlabel("Actual Target Y")
    plt.ylabel("Predicted Target Y")
    plt.title("Actual vs Predicted Hyperplane Values")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.stem(range(1, n_samples + 1), residuals, linefmt="b-", markerfmt="bo", basefmt="r-")
    plt.xlabel("Sample Index")
    plt.ylabel("Residual Error (Y - Y_pred)")
    plt.title("Residual Error Breakdown")
    plt.grid(True)

    plot_path = os.path.join(os.path.dirname(__file__), "linear_regression_plot.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\nLinear regression plot saved successfully to {plot_path}")

    print("\nExperiment 06 executed successfully!")


if __name__ == "__main__":
    main()
