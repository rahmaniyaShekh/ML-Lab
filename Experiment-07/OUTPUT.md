# Execution Output - Experiment 07

## Environment & Run Details
- **Script Executed**: `experiment_07.py`
- **Working Directory**: `Experiment-07`
- **Python Version**: `3.13.2`

## Terminal Output (`stdout`)
```text
============================================================
EXPERIMENT 07: DISTANCE MEASURES IN N-DIMENSIONAL FEATURE SPACE
============================================================

Dataset Sample Points:
  PointID  Dim1  Dim2  Dim3  Dim4
0      P1   2.5   3.0   1.5   4.0
1      P2   1.0   5.5   2.0   3.5
2      P3   4.0   2.0   3.5   1.0
3      P4   5.0   1.5   4.0   2.5
4      P5   3.2   4.1   2.8   3.9

--- Pairwise Distance Calculations ---

Distance Summary Table:
   Pair  Euclidean (L2)  Manhattan (L1)  Minkowski (p=3)  Cosine Distance  Chebyshev (L-inf)
P1 - P2        3.000000             5.0         2.680054         0.097529                2.5
P1 - P3        4.031129             7.5         3.402046         0.243440                3.0
P1 - P4        4.123106             8.0         3.361975         0.189620                2.5
P1 - P5        1.843909             3.2         1.570285         0.021179                1.3
P2 - P3        5.454356            10.5         4.462654         0.358351                3.5
P2 - P4        6.082763            11.0         5.155137         0.381312                4.0
P2 - P5        2.756810             4.8         2.408305         0.077541                2.2
P3 - P4        1.936492             3.5         1.666111         0.026359                1.5
P3 - P5        3.734970             6.5         3.255572         0.149812                2.9
P4 - P5        3.660601             7.0         3.032245         0.134522                2.6

Distance heatmap saved successfully to D:\vs code\Ml-Lab\Experiment-07\distance_heatmap.png

Experiment 07 executed successfully!
```
