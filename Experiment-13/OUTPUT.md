# Execution Output - Experiment 13

## Environment & Run Details
- **Script Executed**: `experiment_13.py`
- **Working Directory**: `Experiment-13`
- **Python Version**: `3.13.2`

## Terminal Output (`stdout`)
```text
============================================================
EXPERIMENT 13: SUPPORT VECTOR MACHINE (SVM), ROC CURVE & AUC
============================================================

Dataset Shape: (400, 5)
Features: ['B1', 'B2', 'B3', 'B4']
Class Distribution: {1: 199, 2: 201}
Train Samples: 268 | Test Samples: 132

--- Model Performance Summary ---
SVM Test Accuracy:      98.48%
Area Under Curve (AUC): 0.9972

Confusion Matrix (rows = actual, cols = predicted):
[[66  0]
 [ 2 64]]

Classification Report:
              precision    recall  f1-score   support

           1     0.9706    1.0000    0.9851        66
           2     1.0000    0.9697    0.9846        66

    accuracy                         0.9848       132
   macro avg     0.9853    0.9848    0.9848       132
weighted avg     0.9853    0.9848    0.9848       132

ROC curve plot successfully saved to D:\vs code\Ml-Lab\Experiment-13\roc_curve.png

Experiment 13 executed successfully!
```
