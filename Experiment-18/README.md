# Experiment 18: PCA Dimensionality Reduction on Large Dataset

## Objective
Implement Principal Component Analysis (PCA) on a large multi-feature dataset ($100 \times 15$), calculate cumulative variance retention, determine optimal component truncation threshold ($95\%$ variance target), and save scree plot visual analysis.

## Mathematical Formulation

### 1. Cumulative Variance Retention
For $k$ selected principal components out of $d$ total features:
$$ \text{Cumulative Variance}(k) = \frac{\sum_{i=1}^{k} \lambda_i}{\sum_{j=1}^{d} \lambda_j} $$

### 2. Truncation Selection Criterion
Select minimal $k^*$ such that:
$$ k^* = \arg\min_{k} \left\{ \text{Cumulative Variance}(k) \ge 0.95 \right\} $$

## How to Run
```bash
python experiment_18.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![PCA Scree and Cumulative Variance Plot](./pca_variance_plot.png)
