# Experiment 19: UMAP Dimensionality Reduction on Large Dataset

## Objective
Implement UMAP (Uniform Manifold Approximation and Projection) non-linear dimensionality reduction on a multi-feature dataset, analyze local structure preservation, and visually compare performance against linear PCA.

## Mathematical & Algorithmic Formulation

### 1. Fuzzy Simplicial Set Construction
UMAP models local manifold structure by computing weighted high-dimensional edge probabilities $p_{i|j}$ using directional distances $d(x_i, x_j)$:
$$ p_{i|j} = \exp\left( -\frac{\max(0, d(x_i, x_j) - \rho_i)}{\sigma_i} \right) $$

Symmetric high-dimensional graph fuzzy union:
$$ p_{ij} = p_{i|j} + p_{j|i} - p_{i|j} p_{j|i} $$

### 2. Low-Dimensional Embedding Optimization
Minimizes fuzzy set cross-entropy between high-dimensional similarities $p_{ij}$ and low-dimensional similarities $q_{ij}$:
$$ \mathcal{L}_{UMAP} = \sum_{i \neq j} \left[ p_{ij} \log \frac{p_{ij}}{q_{ij}} + (1 - p_{ij}) \log \frac{1 - p_{ij}}{1 - q_{ij}} \right] $$

## How to Run
```bash
python experiment_19.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![UMAP vs PCA 2D Projection](./umap_vs_pca.png)
