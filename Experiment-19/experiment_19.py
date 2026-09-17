"""
Experiment 19: Implement dimensionality reduction - UMAP upon a large dataset and perform the analysis.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import umap
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def main():
    print("="*60)
    print("EXPERIMENT 19: UMAP DIMENSIONALITY REDUCTION & MANIFOLD ANALYSIS")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    # Synthesize larger dataset by replication + Gaussian noise
    np.random.seed(42)
    base_features = df.drop(columns=['Class']).values
    base_labels = df['Class'].values

    large_X_list, large_y_list = [], []
    for _ in range(15):
        noise = np.random.normal(0, 0.25, base_features.shape)
        large_X_list.append(base_features + noise)
        large_y_list.append(base_labels)

    large_X = np.vstack(large_X_list)
    large_y = np.concatenate(large_y_list)

    n_samples, n_features = large_X.shape
    print(f"\nExpanded Dataset Size: {n_samples} samples across {n_features} dimensions")

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(large_X)

    # 1. Apply UMAP
    print("\n--- 1. Computing UMAP 2D Manifold Embedding ---")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
    embedding_umap = reducer.fit_transform(X_scaled)

    # 2. Apply PCA for Comparison
    print("--- 2. Computing PCA 2D Embedding for Comparison ---")
    pca = PCA(n_components=2)
    embedding_pca = pca.fit_transform(X_scaled)

    # Plot UMAP vs PCA Side-by-Side Comparison
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    for cls in np.unique(large_y):
        mask = (large_y == cls)
        plt.scatter(embedding_umap[mask, 0], embedding_umap[mask, 1], label=cls, alpha=0.7)
    plt.title("UMAP 2D Projection (Non-linear Manifold)")
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    for cls in np.unique(large_y):
        mask = (large_y == cls)
        plt.scatter(embedding_pca[mask, 0], embedding_pca[mask, 1], label=cls, alpha=0.7)
    plt.title("PCA 2D Projection (Linear Global Variance)")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.legend()
    plt.grid(True)

    plot_path = os.path.join(os.path.dirname(__file__), "umap_vs_pca.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"\nUMAP vs PCA comparison plot saved to {plot_path}")

    print("\nExperiment 19 executed successfully!")

if __name__ == "__main__":
    main()
