"""
Experiment 15: Implement K-Means clustering algorithm. Demonstrate output with varying values of K.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


def main():
    print("=" * 60)
    print("EXPERIMENT 15: K-MEANS CLUSTERING WITH VARYING K VALUES")
    print("=" * 60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    X = df[["X1", "X2"]].values

    k_values = [2, 3, 4, 5]
    inertias = []

    fig_clusters, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.ravel()

    print("\n--- Evaluating K-Means Performance Across K Values ---")
    for idx, k in enumerate(k_values):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        inertia = kmeans.inertia_
        inertias.append(inertia)
        print(
            f"K = {k:2d} | Within-Cluster Sum of Squares (Inertia): {inertia:8.4f} | Cluster Centroids:\n{np.round(kmeans.cluster_centers_, 2)}"
        )

        ax = axes[idx]
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=60, edgecolor="k")
        ax.scatter(
            kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            c="red",
            marker="X",
            s=150,
            label="Centroids",
        )
        ax.set_title(f"K-Means Clustering (K = {k}, WCSS = {inertia:.2f})")
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)

    clusters_path = os.path.join(os.path.dirname(__file__), "kmeans_clusters.png")
    fig_clusters.tight_layout()
    fig_clusters.savefig(clusters_path, dpi=300)
    plt.close(fig_clusters)
    print(f"\nCluster visualization saved successfully to {clusters_path}")

    # Plot Elbow Curve
    plt.figure(figsize=(7, 4))
    plt.plot(k_values, inertias, "bo-", linewidth=2, markersize=8)
    plt.xticks(k_values)
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia / WCSS")
    plt.title("Elbow Method for Optimal K Selection")
    plt.grid(True)

    plot_path = os.path.join(os.path.dirname(__file__), "elbow_plot.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Elbow plot saved successfully to {plot_path}")

    print("\nExperiment 15 executed successfully!")


if __name__ == "__main__":
    main()
