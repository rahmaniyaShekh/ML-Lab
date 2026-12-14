"""
Experiment 07: Compute different distance measures between sample points in N-dimensional feature space.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import euclidean, cityblock, minkowski, cosine, chebyshev, cdist


def compute_distances(p1, p2):
    return {
        "Euclidean (L2)": euclidean(p1, p2),
        "Manhattan (L1)": cityblock(p1, p2),
        "Minkowski (p=3)": minkowski(p1, p2, p=3),
        "Cosine Distance": cosine(p1, p2),
        "Chebyshev (L-inf)": chebyshev(p1, p2),
    }


def main():
    print("=" * 60)
    print("EXPERIMENT 07: DISTANCE MEASURES IN N-DIMENSIONAL FEATURE SPACE")
    print("=" * 60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    print("\nDataset Sample Points:")
    print(df)

    points = df[["Dim1", "Dim2", "Dim3", "Dim4"]].values
    point_ids = df["PointID"].values

    print("\n--- Pairwise Distance Calculations ---")
    results = []
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            p1, p2 = points[i], points[j]
            id1, id2 = point_ids[i], point_ids[j]
            dists = compute_distances(p1, p2)
            dists["Pair"] = f"{id1} - {id2}"
            results.append(dists)

    res_df = pd.DataFrame(results)
    cols = [
        "Pair",
        "Euclidean (L2)",
        "Manhattan (L1)",
        "Minkowski (p=3)",
        "Cosine Distance",
        "Chebyshev (L-inf)",
    ]
    res_df = res_df[cols]

    print("\nDistance Summary Table:")
    print(res_df.to_string(index=False))

    # Compute Euclidean Distance Matrix & Plot Heatmap
    dist_matrix = cdist(points, points, metric="euclidean")

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        dist_matrix,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        xticklabels=point_ids,
        yticklabels=point_ids,
    )
    plt.title("N-Dimensional Pairwise Euclidean Distance Matrix")

    plot_path = os.path.join(os.path.dirname(__file__), "distance_heatmap.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\nDistance heatmap saved successfully to {plot_path}")

    print("\nExperiment 07 executed successfully!")


if __name__ == "__main__":
    main()
