# Experiment 06: Linear Regression & Hyperplane Fitting in N-Dimensional Space

## Objective
Fit a best-fit hyperplane $y = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_n x_n$ to sample points in $N$-dimensional space using Linear Regression, and compute the Sum of Residual Errors (SSR).

## Mathematical Formulation

### 1. Matrix Representation & Normal Equation
The linear system is expressed as:
$$ \mathbf{Y} = \mathbf{X}_b \boldsymbol{\theta} + \boldsymbol{\epsilon} $$

The closed-form least-squares estimator $\boldsymbol{\theta}^*$ minimizing the residual sum of squares is given by:
$$ \boldsymbol{\theta}^* = (\mathbf{X}_b^T \mathbf{X}_b)^{-1} \mathbf{X}_b^T \mathbf{Y} $$

### 2. Residual Metrics
Residual error vector:
$$ \mathbf{e} = \mathbf{Y} - \hat{\mathbf{Y}} $$

Sum of Squared Residuals (SSR):
$$ \text{SSR} = \sum_{i=1}^{m} (y_i - \hat{y}_i)^2 = \mathbf{e}^T \mathbf{e} $$

Root Mean Squared Error (RMSE):
$$ \text{RMSE} = \sqrt{\frac{1}{m} \text{SSR}} $$

## How to Run
```bash
python experiment_06.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![Linear Regression Fit and Residuals](./linear_regression_plot.png)
