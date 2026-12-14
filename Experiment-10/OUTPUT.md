# Execution Output - Experiment 10

## Environment & Run Details
- **Script Executed**: `experiment_10.py`
- **Working Directory**: `Experiment-10`
- **Python Version**: `3.13.2`

## Terminal Output (`stdout`)
```text
============================================================
EXPERIMENT 10: REGRESSION TREE FOR COST ESTIMATION
============================================================

Dataset Overview:
   SquareFeet  Bedrooms  AgeYears  LocationScore    Cost
0        1200         2        10             75  250000
1        1500         3         5             82  320000
2        1800         3        15             68  310000
3        2400         4         2             90  480000
4         900         1        20             60  180000

--- Regression Tree Decision Rules ---
|--- SquareFeet <= 1900.00
|   |--- SquareFeet <= 1350.00
|   |   |--- LocationScore <= 67.50
|   |   |   |--- value: [195000.00]
|   |   |--- LocationScore >  67.50
|   |   |   |--- value: [250000.00]
|   |--- SquareFeet >  1350.00
|   |   |--- SquareFeet <= 1550.00
|   |   |   |--- value: [320000.00]
|   |   |--- SquareFeet >  1550.00
|   |   |   |--- value: [305000.00]
|--- SquareFeet >  1900.00
|   |--- AgeYears <= 3.00
|   |   |--- LocationScore <= 92.50
|   |   |   |--- value: [480000.00]
|   |   |--- LocationScore >  92.50
|   |   |   |--- value: [550000.00]
|   |--- AgeYears >  3.00
|   |   |--- AgeYears <= 6.00
|   |   |   |--- value: [410000.00]
|   |   |--- AgeYears >  6.00
|   |   |   |--- value: [420000.00]


--- Model Performance Metrics ---
Mean Squared Error (MSE):  $50,000,000.00
Root Mean Sq Error (RMSE): $7,071.07
R-squared Score (R^2):      0.9961

--- Query House Cost Estimation ---
 SquareFeet  Bedrooms  AgeYears  LocationScore
       1750         3         6             80
Estimated Cost: $305,000.00

Regression tree plot saved successfully to D:\vs code\Ml-Lab\Experiment-10\regression_tree_plot.png

Experiment 10 executed successfully!
```
