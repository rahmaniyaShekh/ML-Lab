# Execution Output - Experiment 09

## Environment & Run Details
- **Script Executed**: `experiment_09.py`
- **Working Directory**: `Experiment-09`
- **Python Version**: `3.13.2`

## Terminal Output (`stdout`)
```text
============================================================
EXPERIMENT 09: DECISION TREE CLASSIFICATION & INFERENCE
============================================================

Training Dataset:
    Outlook Temperature Humidity  Windy PlayTennis
0     Sunny         Hot     High  False         No
1     Sunny         Hot     High   True         No
2  Overcast         Hot     High  False        Yes
3     Rainy        Mild     High  False        Yes
4     Rainy        Cool   Normal  False        Yes
5     Rainy        Cool   Normal   True         No
6  Overcast        Cool   Normal   True        Yes
7     Sunny        Mild     High  False         No
8     Sunny        Cool   Normal  False        Yes
9     Rainy        Mild   Normal  False        Yes

--- Learned Decision Tree Structure ---
|--- Outlook <= 1.50
|   |--- Windy <= 0.50
|   |   |--- class: Yes
|   |--- Windy >  0.50
|   |   |--- Outlook <= 0.50
|   |   |   |--- class: Yes
|   |   |--- Outlook >  0.50
|   |   |   |--- class: No
|--- Outlook >  1.50
|   |--- Humidity <= 0.50
|   |   |--- class: No
|   |--- Humidity >  0.50
|   |   |--- class: Yes

Decision tree diagram saved successfully to D:\vs code\Ml-Lab\Experiment-09\decision_tree_diagram.png

--- New Sample Inference ---
New Sample Features:
Outlook Temperature Humidity  Windy
  Sunny        Cool     High  False

Predicted Classification ('PlayTennis'): => No

Experiment 09 executed successfully!
```
