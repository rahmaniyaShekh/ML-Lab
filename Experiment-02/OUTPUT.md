# Execution Output - Experiment 02

## Environment & Run Details
- **Script Executed**: `experiment_02.py`
- **Working Directory**: `Experiment-02`
- **Python Version**: `3.13.2`

## Terminal Output (`stdout`)
```text
============================================================
EXPERIMENT 02: SPLITTING INDEPENDENT (X) AND DEPENDENT (Y) VARIABLES
============================================================

Original Dataset Preview:
   Age  Experience  Income  CreditScore  Approved
0   25           1   35000          650         0
1   30           5   60000          710         1
2   45          15  120000          780         1
3   22           0   28000          590         0
4   35           8   85000          690         1
5   50          22  150000          820         1
6   28           3   45000          640         0
7   40          12   95000          730         1
8   24           1   32000          610         0
9   38          10   90000          700         1

--- Independent Variables (X Matrix) ---
Shape of X: (10, 4)
   Age  Experience  Income  CreditScore
0   25           1   35000          650
1   30           5   60000          710
2   45          15  120000          780
3   22           0   28000          590
4   35           8   85000          690
5   50          22  150000          820
6   28           3   45000          640
7   40          12   95000          730
8   24           1   32000          610
9   38          10   90000          700

--- Dependent Variable (Y Vector) ---
Shape of Y: (10,)
0    0
1    1
2    1
3    0
4    1
5    1
6    0
7    1
8    0
9    1
Name: Approved, dtype: int64

Plot saved successfully to D:\vs code\Ml-Lab\Experiment-02\feature_target_plot.png

Experiment 02 executed successfully!
```
