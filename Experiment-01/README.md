# Experiment 01: Basic exercises on Python Machine Learning Packages (NumPy, Pandas, Matplotlib)

## Objective
Demonstrate fundamental operations using core Python machine learning libraries: NumPy (numerical operations & vectorization), Pandas (data manipulation & analysis), and Matplotlib (data visualization).

## Algorithm / Conceptual Breakdown
1. **NumPy**: Provides high-performance N-dimensional array objects, broadcasting functions, and linear algebra utilities.
2. **Pandas**: Offers structures like 'DataFrame' and 'Series' for handling tabular data, statistical profiling, and reading/writing CSV formats.
3. **Matplotlib**: A comprehensive plotting library for static, animated, and interactive visualizations.

## Code Structure & File Description
- `dataset.csv`: Contains numerical feature columns (`Feature1`, `Feature2`, `Feature3`) and a binary classification `Target`.
- `experiment_01.py`: Python script loading the CSV, performing matrix operations, computing descriptive statistics, and generating plots.
- `plot.png`: Generated plot visualizing feature distributions and scatter plots.

## How to Run
```bash
python experiment_01.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![NumPy, Pandas, Matplotlib Plot](./plot.png)

## Sample Output
```text
============================================================
EXPERIMENT 01: BASIC EXERCISES ON NUMPY, PANDAS, MATPLOTLIB
============================================================

--- 1. NumPy Demonstration ---
Original Array: [12.5 15.2 11.8 18.4 10.2 16.7 13.1 19.  14.3 10.8]
Mean: 14.20, Std Dev: 2.92

--- 2. Pandas Demonstration ---
First 5 rows of Dataset:
   Feature1  Feature2  Feature3  Target
0      12.5       3.4      56.1       0
1      15.2       4.1      62.8       1
...

Plot saved successfully to plot.png
Experiment 01 executed successfully!
```
