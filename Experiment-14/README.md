# Experiment 14: Principal Component Analysis (PCA) Feature Reduction

## Objective
Implement feature dimensionality reduction using Principal Component Analysis (PCA) by computing the covariance matrix, extracting eigenvalues/eigenvectors, and projecting high-dimensional data onto orthogonal principal components.

## Mathematical Formulation

### 1. Standardization
Zero-center and scale features:
$$ \mathbf{Z} = \frac{\mathbf{X} - \boldsymbol{\mu}}{\boldsymbol{\sigma}} $$

### 2. Covariance Matrix & Eigenvalue Decomposition
Compute feature covariance matrix $\mathbf{\Sigma}$:
$$ \mathbf{\Sigma} = \frac{1}{m - 1} \mathbf{Z}^T \mathbf{Z} $$

Solve characteristic equation for eigenvalues $\lambda$ and eigenvectors $\mathbf{v}$:
$$ \mathbf{\Sigma} \mathbf{v} = \lambda \mathbf{v} $$

### 3. Feature Projection
Transform data onto top $k$ principal eigenvectors $\mathbf{W}_k = [\mathbf{v}_1, \dots, \mathbf{v}_k]$:
$$ \mathbf{X}_{reduced} = \mathbf{Z} \mathbf{W}_k $$

Explained variance ratio for component $j$:
$$ \text{EVR}_j = \frac{\lambda_j}{\sum_{i=1}^{d} \lambda_i} $$

## How to Run
```bash
python experiment_14.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![PCA 2D Projection](./pca_2d_plot.png)
