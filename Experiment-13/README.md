# Experiment 13: Support Vector Machine (SVM), ROC Curve & AUC

## Objective
Implement Support Vector Machine (SVM) classification, evaluate classification accuracy, generate Receiver Operating Characteristic (ROC) curve, and compute Area Under Curve (AUC) score.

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
'''bash
python experiment_13.py
'''
