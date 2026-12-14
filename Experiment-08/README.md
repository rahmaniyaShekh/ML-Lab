# Experiment 08: Logistic Regression Classifier from CSV Dataset

## Objective
Implement Logistic Regression on a binary classification dataset stored in CSV format and compute the classification accuracy metrics.

## Mathematical Formulation
Logistic Regression uses the Sigmoid Function $\sigma(z)$ to map real-valued linear outputs $z = \mathbf{w}^T \mathbf{x} + b$ into probabilities $P(y=1|\mathbf{x}) \in (0, 1)$:

$$ \sigma(z) = \frac{1}{1 + e^{-z}} $$

The binary cross-entropy loss function is minimized:
$$ J(\mathbf{w}, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(\sigma(z^{(i)})) + (1 - y^{(i)}) \log(1 - \sigma(z^{(i)})) \right] $$

Accuracy metric:
$$ \text{Accuracy} = \frac{\text{Number of Correct Predictions}}{\text{Total Samples}} \times 100\% $$

## How to Run
```bash
python experiment_08.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![Logistic Regression Decision Boundary](./logistic_regression_plot.png)
