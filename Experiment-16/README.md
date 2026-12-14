# Experiment 16: Ensemble Learning (Bagging vs. Boosting)

## Objective
Implement and compare Bagging (Bootstrap Aggregation - Random Forest, Bagging Classifier) and Boosting (AdaBoost, Gradient Boosting) ensemble architectures against a baseline single Decision Tree model.

## Theoretical Comparison

### 1. Bagging (Bootstrap Aggregating)
- **Mechanism**: Trains $M$ base models independently on bootstrap sub-samples drawn with replacement.
- **Aggregation**: Majority voting (classification) or averaging (regression):
  $$ f_{bag}(\mathbf{x}) = \frac{1}{M} \sum_{m=1}^{M} f_m(\mathbf{x}) $$
- **Primary Benefit**: Reduces model variance without increasing bias.

### 2. Boosting
- **Mechanism**: Sequential training where each subsequent estimator focuses on misclassified samples from previous iterations by reweighting data points.
- **Aggregation**: Weighted combination:
  $$ f_{boost}(\mathbf{x}) = \text{sign}\left( \sum_{m=1}^{M} \alpha_m f_m(\mathbf{x}) \right) $$
- **Primary Benefit**: Reduces model bias and builds strong learners from weak base learners.

## How to Run
```bash
python experiment_16.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![Ensemble Architectures Comparison](./ensemble_comparison_plot.png)
