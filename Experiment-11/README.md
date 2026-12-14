# Experiment 11: k-Nearest Neighbors (k-NN) Classification & Confusion Matrix

## Objective
Implement the $k$-Nearest Neighbors ($k$-NN) instance-based classification algorithm, report correct versus incorrect predictions, and calculate confusion matrix parameters ($TP, TN, FP, FN$, Precision, Recall, F1-score).

## Mathematical Formulation

### 1. Distance Metric & Majority Vote
Distance between test instance $\mathbf{x}^*$ and training samples $\mathbf{x}_i$:
$$ d(\mathbf{x}^*, \mathbf{x}_i) = \sqrt{\sum_{j=1}^{d} (x^*_j - x_{i,j})^2} $$
Predicted class is assigned by majority vote over the $k$ nearest neighbors:
$$ \hat{y} = \arg\max_c \sum_{i \in N_k(\mathbf{x}^*)} \mathbb{I}(y_i = c) $$

### 2. Confusion Matrix Parameters
- **True Positives ($TP$)**: Correctly predicted positive instances.
- **True Negatives ($TN$)**: Correctly predicted negative instances.
- **False Positives ($FP$)**: Negatives incorrectly classified as positive (Type I error).
- **False Negatives ($FN$)**: Positives incorrectly classified as negative (Type II error).
- **Precision**: $\frac{TP}{TP + FP}$
- **Recall**: $\frac{TP}{TP + FN}$
- **F1-Score**: $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$

## How to Run
```bash
python experiment_11.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![k-NN Confusion Matrix](./confusion_matrix_plot.png)
