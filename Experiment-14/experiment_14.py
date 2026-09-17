"""
Experiment 14: Write a program to implement feature reduction using Principal Component Analysis (PCA).
"""

import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("="*60)
    print("EXPERIMENT 14: PRINCIPAL COMPONENT ANALYSIS (PCA) FEATURE REDUCTION")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    print("\nOriginal 5-Dimensional Dataset Preview:")
    print(df.head())

    X = df.values

    # 1. Standardize Features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. Custom Covariance Eigen-Decomposition Step
    cov_matrix = np.cov(X_scaled.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

    print("\n--- Eigen-Decomposition Statistics ---")
    print("Eigenvalues:\n", np.round(eigenvalues, 4))

    # Sort eigenvalues & eigenvectors
    idx = np.argsort(eigenvalues)[::-1]
    sorted_eigenvalues = eigenvalues[idx]

    exp_var_custom = sorted_eigenvalues / np.sum(sorted_eigenvalues)
    print("Custom Explained Variance Ratios:\n", np.round(exp_var_custom, 4))

    # 3. Scikit-Learn PCA (Reduce to 2 Principal Components)
    n_components = 2
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    df_pca = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])

    print(f"\n--- Reduced {n_components}-Component Dataset Preview ---")
    print(df_pca.head())

    print("\nScikit-Learn Explained Variance Ratio per Component:")
    for i, ratio in enumerate(pca.explained_variance_ratio_):
        print(f"Component PC{i+1}: {ratio * 100:.2f}% variance explained")

    print(f"Total Cumulative Explained Variance: {np.sum(pca.explained_variance_ratio_) * 100:.2f}%")

    print("\nExperiment 14 executed successfully!")

if __name__ == "__main__":
    main()
