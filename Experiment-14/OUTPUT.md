# Execution Output - Experiment 14

## Environment & Run Details
- **Script Executed**: `experiment_14.py`
- **Working Directory**: `Experiment-14`
- **Python Version**: `3.13.2`

## Terminal Output (`stdout`)
```text
============================================================
EXPERIMENT 14: PRINCIPAL COMPONENT ANALYSIS (PCA) FEATURE REDUCTION
============================================================

Original 5-Dimensional Dataset Preview:
    F1   F2   F3   F4   F5
0  2.5  2.4  1.8  3.2  0.5
1  0.5  0.7  0.4  1.1  0.1
2  2.2  2.9  2.1  3.8  0.6
3  1.9  2.2  1.7  2.9  0.4
4  3.1  3.0  2.8  4.1  0.8

--- Eigen-Decomposition Statistics ---
Eigenvalues:
 [5.397  0.0906 0.0516 0.0096 0.0068]
Custom Explained Variance Ratios:
 [0.9715 0.0163 0.0093 0.0017 0.0012]

--- Reduced 2-Component Dataset Preview ---
        PC1       PC2
0  1.384588  0.240077
1 -3.564374 -0.191882
2  2.192580 -0.564842
3  0.487266 -0.158097
4  3.833061  0.284463

Scikit-Learn Explained Variance Ratio per Component:
Component PC1: 97.15% variance explained
Component PC2: 1.63% variance explained
Total Cumulative Explained Variance: 98.78%

PCA 2D plot saved successfully to D:\vs code\Ml-Lab\Experiment-14\pca_2d_plot.png

Experiment 14 executed successfully!
```
