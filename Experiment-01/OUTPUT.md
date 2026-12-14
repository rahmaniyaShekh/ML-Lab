# Execution Output - Experiment 01

## Environment & Run Details
- **Script Executed**: `experiment_01.py`
- **Working Directory**: `Experiment-01`
- **Python Version**: `3.13.2`

## Terminal Output (`stdout`)
```text
============================================================
EXPERIMENT 01: BASIC EXERCISES ON NUMPY, PANDAS, MATPLOTLIB
============================================================

--- 1. NumPy Demonstration ---
Original Array: [12.5 15.2 11.8 18.4 10.2 16.7 13.1 19.  14.3 10.8]
Mean: 14.20, Std Dev: 2.92
Reshaped 2D Matrix (5x2):
[[12.5 15.2]
 [11.8 18.4]
 [10.2 16.7]
 [13.1 19. ]
 [14.3 10.8]]

--- 2. Pandas Demonstration ---
First 5 rows of Dataset:
   Feature1  Feature2  Feature3  Target
0      12.5       3.4      56.1       0
1      15.2       4.1      62.8       1
2      11.8       2.9      49.5       0
3      18.4       5.2      71.0       1
4      10.2       2.1      45.0       0

DataFrame Info:
<class 'pandas.DataFrame'>
RangeIndex: 10 entries, 0 to 9
Data columns (total 4 columns):
 #   Column    Non-Null Count  Dtype  
---  ------    --------------  -----  
 0   Feature1  10 non-null     float64
 1   Feature2  10 non-null     float64
 2   Feature3  10 non-null     float64
 3   Target    10 non-null     int64  
dtypes: float64(3), int64(1)
memory usage: 452.0 bytes
None

Summary Statistics:
        Feature1   Feature2   Feature3     Target
count  10.000000  10.000000  10.000000  10.000000
mean   14.200000   3.800000  59.420000   0.500000
std     3.079683   1.132353  10.179915   0.527046
min    10.200000   2.100000  45.000000   0.000000
25%    11.975000   3.025000  51.150000   0.000000
50%    13.700000   3.750000  59.150000   0.500000
75%    16.325000   4.625000  67.000000   1.000000
max    19.000000   5.500000  75.300000   1.000000

--- 3. Matplotlib Demonstration ---
Plot saved successfully to D:\vs code\Ml-Lab\Experiment-01\plot.png

Experiment 01 executed successfully!
```
