# Experiment 13: Support Vector Machine (SVM), ROC Curve & AUC

## Objective
Implement Support Vector Machine (SVM) classification, evaluate classification accuracy, generate Receiver Operating Characteristic (ROC) curve, and compute Area Under Curve (AUC) score.

## Dataset
`dataset.csv` is converted from the LISS-III satellite image sample (`Experiment-15/Liss_III.xlsx`): 400 pixels described by four spectral band values (`B1`, `B2`, `B3`, `B4`) with a binary land-cover class `Target` (1 or 2; 199 / 201 samples). Class 2 is treated as the positive class for the ROC curve.

## Method
- Stratified 67% / 33% train-test split (`random_state=42`).
- Band values standardized with `StandardScaler`, then classified by an RBF-kernel `SVC`.
- ROC curve and AUC computed from the SVM decision function scores.

## Results
| Metric | Value |
|---|---|
| Test Accuracy | 98.48% |
| AUC | 0.9972 |

See [OUTPUT.md](./OUTPUT.md) for the confusion matrix and classification report.

![SVM ROC Curve](./roc_curve.png)

## Mathematical Formulation

### 1. SVM Maximum Margin Optimization
The primal optimization problem for linear/kernel SVM:
$$ \min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^{m} \xi_i $$
subject to:
$$ y_i (\mathbf{w}^T \phi(\mathbf{x}_i) + b) \ge 1 - \xi_i, \quad \xi_i \ge 0 $$

### 2. ROC Curve & AUC Metric
- **True Positive Rate (TPR / Recall)**: $\text{TPR} = \frac{TP}{TP + FN}$
- **False Positive Rate (FPR)**: $\text{FPR} = \frac{FP}{FP + TN}$
- **Area Under Curve (AUC)**: Integral of TPR with respect to FPR:
  $$ \text{AUC} = \int_{0}^{1} \text{TPR}(\text{FPR}) \, d(\text{FPR}) $$

## How to Run
```bash
python experiment_13.py
```
