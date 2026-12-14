# Execution Output - Experiment 03

## Environment & Run Details
- **Script Executed**: `experiment_03.py`
- **Working Directory**: `Experiment-03`
- **Python Version**: `3.13.2`

## Terminal Output (`stdout`)
```text
============================================================
EXPERIMENT 03: DATAFRAME OPERATIONS & PREPROCESSING PIPELINE
============================================================

--- (a) Retrieving Column 'Height' ---
0    175
1    160
2    180
3    175
4    165
5    170
6    185
7    155
8    175
9    190
Name: Height, dtype: int64

--- (b) DataFrame Summary & Statistics ---
            Height     Weight        Age        Income Category
count    10.000000   9.000000   9.000000     10.000000       10
unique         NaN        NaN        NaN           NaN        2
top            NaN        NaN        NaN           NaN        A
freq           NaN        NaN        NaN           NaN        7
mean    173.000000  70.555556  30.555556  58000.000000      NaN
std      10.852547  13.096861   7.828012  19055.474571      NaN
min     155.000000  50.000000  22.000000  35000.000000      NaN
25%     166.250000  65.000000  25.000000  48500.000000      NaN
50%     175.000000  70.000000  28.000000  50000.000000      NaN
75%     178.750000  80.000000  35.000000  65500.000000      NaN
max     190.000000  90.000000  45.000000  95000.000000      NaN

--- (c) Mean & Standard Deviation of Numerical Features ---
Feature: Height     | Mean:   173.00 | Std Dev:    10.85
Feature: Weight     | Mean:    70.56 | Std Dev:    13.10
Feature: Age        | Mean:    30.56 | Std Dev:     7.83
Feature: Income     | Mean: 58000.00 | Std Dev: 19055.47

--- (d) Data Preprocessing ---
Initial row count: 10
Row count after removing duplicates: 8

Missing values before imputation:
Height      0
Weight      1
Age         1
Income      0
Category    0
dtype: int64
Imputed missing values in 'Weight' with median value: 70.0
Imputed missing values in 'Age' with median value: 30.0

Standardized Numerical Features (Z-score mean=0, std=1 preview):
     Height    Weight       Age    Income
0  0.218218 -0.047727 -0.954683 -0.507346
1 -1.091089 -1.193185 -0.260368 -0.761019
2  0.654654  0.715911  0.433947  0.507346

Normalized Numerical Features (Min-Max [0, 1] preview):
     Height  Weight       Age    Income
0  0.571429   0.500  0.130435  0.250000
1  0.142857   0.125  0.347826  0.166667
2  0.714286   0.750  0.565217  0.583333

Target Class Distribution ('Category'):
Category
A    5
B    3
Name: count, dtype: int64

Scaling comparison plot saved successfully to D:\vs code\Ml-Lab\Experiment-03\scaling_comparison.png

--- (e) Train-Test Dataset Splitting ---
X_train shape: (5, 4), Y_train shape: (5,)
X_test shape:  (3, 4), Y_test shape:  (3,)

Experiment 03 executed successfully!
```
