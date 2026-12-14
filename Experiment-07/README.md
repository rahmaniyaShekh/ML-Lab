# Experiment 07: Distance Measures in N-Dimensional Feature Space

## Objective
Write a Python program to calculate various geometric and spatial distance measures between data points in an $N$-dimensional feature space.

## Mathematical Definitions

Given two points $\mathbf{u} = (u_1, u_2, \dots, u_n)$ and $\mathbf{v} = (v_1, v_2, \dots, v_n)$:

1. **Euclidean Distance ($L_2$ norm)**:
   $$ d_{Euc}(\mathbf{u}, \mathbf{v}) = \sqrt{\sum_{i=1}^{n} (u_i - v_i)^2} $$

2. **Manhattan Distance ($L_1$ norm)**:
   $$ d_{Man}(\mathbf{u}, \mathbf{v}) = \sum_{i=1}^{n} |u_i - v_i| $$

3. **Minkowski Distance ($L_p$ norm)**:
   $$ d_{Mink}(\mathbf{u}, \mathbf{v}) = \left( \sum_{i=1}^{n} |u_i - v_i|^p \right)^{1/p} $$

4. **Cosine Distance**:
   $$ d_{Cos}(\mathbf{u}, \mathbf{v}) = 1 - \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} $$

5. **Chebyshev Distance ($L_\infty$ norm)**:
   $$ d_{Cheb}(\mathbf{u}, \mathbf{v}) = \max_{i=1 \dots n} |u_i - v_i| $$

## How to Run
```bash
python experiment_07.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![Pairwise Distance Heatmap](./distance_heatmap.png)
