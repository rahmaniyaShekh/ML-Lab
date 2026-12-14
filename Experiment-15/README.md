# Experiment 15: K-Means Clustering Algorithm with Varying K

## Objective
Implement the K-Means unsupervised partition clustering algorithm, evaluate clustering behavior and centroid trajectories under varying cluster numbers $K \in \{2, 3, 4, 5\}$, and determine optimal $K$ via the Elbow Method.

## Mathematical Formulation

### 1. Objective Function (Within-Cluster Sum of Squares / Inertia)
Minimizes total squared Euclidean distance from points to assigned cluster centroids $\boldsymbol{\mu}_k$:
$$ J = \sum_{k=1}^{K} \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2 $$

### 2. Centroid Update Rule
$$ \boldsymbol{\mu}_k = \frac{1}{|C_k|} \sum_{\mathbf{x}_i \in C_k} \mathbf{x}_i $$

## How to Run
```bash
python experiment_15.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![K-Means Clustering for Varying K](./kmeans_clusters.png)

![Elbow Method for Optimal K](./elbow_plot.png)
