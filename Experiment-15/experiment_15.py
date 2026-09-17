"""
Experiment 15: Implement K-Means clustering algorithm. Demonstrate output with varying values of K.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

def main():
    print("="*60)
    print("EXPERIMENT 15: K-MEANS CLUSTERING WITH VARYING K VALUES")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    X = df[['X1', 'X2']].values

    k_values = [2, 3, 4, 5]
    inertias = []

    print("\n--- Evaluating K-Means Performance Across K Values ---")
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertia = kmeans.inertia_
        inertias.append(inertia)
        print(f"K = {k:2d} | Within-Cluster Sum of Squares (Inertia): {inertia:8.4f} | Cluster Centroids:\n{np.round(kmeans.cluster_centers_, 2)}")

    # Plot Elbow Curve
    plt.figure(figsize=(7, 4))
    plt.plot(k_values, inertias, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Inertia / WCSS')
    plt.title('Elbow Method for Optimal K Selection')
    plt.grid(True)

    plot_path = os.path.join(os.path.dirname(__file__), "elbow_plot.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"\nElbow plot saved successfully to {plot_path}")

    print("\nExperiment 15 executed successfully!")

if __name__ == "__main__":
    main()
