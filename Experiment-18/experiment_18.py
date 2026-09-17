"""
Experiment 18: Implement dimensionality reduction - PCA upon a large dataset and perform the analysis.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("="*60)
    print("EXPERIMENT 18: PCA DIMENSIONALITY REDUCTION ON LARGE DATASETS")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    # Synthesize larger matrix (100 samples x 15 features) by repeating/jittering
    np.random.seed(42)
    base_data = df.values
    large_X = np.vstack([base_data + np.random.normal(0, 0.2, base_data.shape) for _ in range(10)])

    n_samples, n_features = large_X.shape
    print(f"\nDataset Dimensions: {n_samples} samples x {n_features} features")

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(large_X)

    # Full PCA
    pca_full = PCA()
    pca_full.fit(X_scaled)

    cum_variance = np.cumsum(pca_full.explained_variance_ratio_)

    print("\n--- Explained Variance Ratio per Principal Component ---")
    for i, (ratio, cum_ratio) in enumerate(zip(pca_full.explained_variance_ratio_, cum_variance)):
        print(f"PC{i+1:2d} | Individual Variance: {ratio*100:6.2f}% | Cumulative Variance: {cum_ratio*100:6.2f}%")

    # Target 95% variance threshold
    k_95 = np.argmax(cum_variance >= 0.95) + 1
    print(f"\nOptimal Components for 95% Variance Retention: k = {k_95} (out of {n_features})")

    # Fit PCA with k_95 components
    pca_opt = PCA(n_components=k_95)
    X_reduced = pca_opt.fit_transform(X_scaled)

    # Plot Scree & Cumulative Variance
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, n_features + 1), cum_variance * 100, 'ro-', label='Cumulative Variance')
    plt.bar(range(1, n_features + 1), pca_full.explained_variance_ratio_ * 100, alpha=0.5, label='Individual Variance')
    plt.axhline(y=95, color='g', linestyle='--', label='95% Threshold')
    plt.xlabel('Principal Component Index')
    plt.ylabel('Percentage of Variance Explained')
    plt.title('Scree & Cumulative Variance Plot for Large Dataset PCA')
    plt.legend()
    plt.grid(True)

    plot_path = os.path.join(os.path.dirname(__file__), "pca_variance_plot.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"\nVariance plot saved successfully to {plot_path}")

    print("\nExperiment 18 executed successfully!")

if __name__ == "__main__":
    main()
