# Experiment 10: Regression Tree for Cost Estimation

## Objective
Construct a Regression Tree model on a continuous numerical dataset to perform cost estimation and evaluate prediction variance ($MSE, RMSE, R^2$).

## Mathematical Formulation
Regression tree splits choose feature threshold $c$ on feature $j$ minimizing the sum of squared errors across left ($R_1$) and right ($R_2$) sub-regions:

$$ \min_{j, c} \left[ \sum_{x_i \in R_1(j,c)} (y_i - \hat{y}_{R_1})^2 + \sum_{x_i \in R_2(j,c)} (y_i - \hat{y}_{R_2})^2 \right] $$

where $\hat{y}_{R_m}$ is the mean response value of training observations in region $R_m$.

## How to Run
```bash
python experiment_10.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![Regression Tree Cost Estimation](./regression_tree_plot.png)
