# Lab 05 — Artificial Neural Network (Backpropagation) — MLPClassifier

⬅️ [Lab 3](Lab-03_Data-Preprocessing-Feature-Selection.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 6](Lab-06_Simple-Linear-Regression.md) ➡️

> **Ek line me:** IRIS flowers ko classify karne ke liye ek Multi-Layer Perceptron (3 hidden layers × 10 neurons) banao jo **backpropagation** se seekhta hai; confusion matrix aur Overall Accuracy (OA) nikalo.

| Dataset | X | y | Split | Record result |
|---|---|---|---|---|
| `IRIS.csv` (150) | `iloc[:, 0:3]` → f1, f2, f3 | `iloc[:, 4]` → class 1/2/3 | 75 : 25 | OA ≈ 97.37 % |

## 1. Program kya karta hai aur kaise

1. **Load:** `pd.read_csv('IRIS.csv')`.
2. **X, y alag:** `X = dataset.iloc[:, 0:3].values` (3 features), `y = dataset.iloc[:, 4].values` (class).
3. **Split:** `train_test_split(X, y, test_size=0.25)` → 112 train / 38 test.
4. **Model:** `MLPClassifier(hidden_layer_sizes=(10, 10, 10), max_iter=1000)`
   - Network: **3 input → [10] → [10] → [10] → 3 output** neurons.
5. **Train (`fit`) = Backpropagation loop:**
   - **Forward pass:** input → hidden layers → output (prediction).
   - **Error:** prediction vs actual ka loss.
   - **Backward pass:** error ko peeche bhej ke har weight ka gradient.
   - **Update:** weights thode badlo (Adam optimizer). → `max_iter` (1000) tak repeat.
6. **Predict:** `mlp.predict(X_test)`.
7. **Evaluate:** `confusion_matrix(y_test, y_pred)` → 3×3 → `OA = (cm[0,0] + cm[1,1] + cm[2,2]) / len(y_test) * 100`.

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `pd.read_csv()` | Pandas | IRIS.csv | 7 |
| 2 | `df.iloc[ ]` | Pandas | `[:, 0:3]` features, `[:, 4]` class | 5 |
| 3 | `.values` | Pandas | iloc ka result → array (sklearn ke liye) | 5 |
| 4 | `train_test_split()` | scikit-learn | 75:25 (random_state nahi → har run alag) | 8 |
| 5 | `MLPClassifier()` | scikit-learn | `hidden_layer_sizes=(10, 10, 10)`, `max_iter=1000` | 1 |
| 6 | `.fit(X, y)` | scikit-learn | ANN train | 9 |
| 7 | `.predict(X)` | scikit-learn | test flowers ki class | 8 |
| 8 | `confusion_matrix()` | scikit-learn | 3×3 (3 classes) → OA | 5 |

**Optional / skip kar sakte ho:**
- `import sklearn` — record me hai par faltu — kahin use nahi hota

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| Pandas | `import pandas as pd` | CSV load + `iloc` |
| scikit-learn | `from sklearn.model_selection import train_test_split`<br>`from sklearn.neural_network import MLPClassifier`<br>`from sklearn.metrics import confusion_matrix` | split, ANN model, evaluation |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> L["Load<br/>dataset = pd.read_csv('IRIS.csv')"]:::load
    L --> XY["X, y alag karo<br/>X = iloc[:, 0:3].values : f1, f2, f3<br/>y = iloc[:, 4].values : class 1/2/3"]:::load
    XY --> SP["Split 75 : 25<br/>train_test_split(X, y, test_size=0.25)"]:::prep
    SP --> M["Model<br/>mlp = MLPClassifier(hidden_layer_sizes=(10, 10, 10),<br/>max_iter=1000)"]:::model
    M --> BP
    subgraph BPL["mlp.fit(X_train, y_train) ke andar - Backpropagation"]
        BP["Forward pass<br/>input to 3 hidden layers to output"]:::model --> ER["Error / loss<br/>predicted vs actual"]:::model
        ER --> BW["Backward pass<br/>error peeche bhejo, gradients nikalo"]:::model
        BW --> UW["Weights update (Adam)"]:::model
        UW -->|"max_iter = 1000 tak repeat"| BP
    end
    UW --> P["Predict<br/>y_pred = mlp.predict(X_test)"]:::model
    P --> CM["cm = confusion_matrix(y_test, y_pred)<br/>3 x 3 matrix"]:::eval
    CM --> OA["OA = (cm[0,0] + cm[1,1] + cm[2,2]) / len(y_test) * 100<br/>about 97 %"]:::eval
    OA --> E(["END"]):::io
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- `hidden_layer_sizes=(10, 10, 10)` → **tuple ki length = layers ki ginti, har number = neurons**.
- `0:3` me **index 0, 1, 2** aate hain (3 features). Charo features chahiye toh `0:4` likho — dono chalega.
- `random_state` nahi diya → har run me split alag → OA thoda alag aayega (record: 97.37 %).
- 3 classes → OA me **3 diagonal** terms. 2 classes (Lab 8, 11, 15) me sirf 2.
- Backprop ka 4-word mantra: **Forward → Error → Backward → Update**.
- Record me `import sklearn` faltu hai, aur notebook me `classification_report` comment hai — dono skip.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix

# Importing the dataset
dataset = pd.read_csv('IRIS.csv')
X = dataset.iloc[:, 0:3].values
y = dataset.iloc[:, 4].values
print(X)
print(y)

# Train-test split (75% train, 25% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

# MLP - Multilayer Perceptron (3 hidden layers x 10 neurons)
mlp = MLPClassifier(hidden_layer_sizes=(10, 10, 10), max_iter=1000)
mlp.fit(X_train, y_train)
y_pred = mlp.predict(X_test)
print(y_pred)
print(y_test)

# Evaluation
cm = confusion_matrix(y_test, y_pred)
print(cm)
OA = (cm[0, 0] + cm[1, 1] + cm[2, 2]) / len(y_test) * 100
print('OA :', OA, '%')
```
</details>

---
⬅️ [Lab 3](Lab-03_Data-Preprocessing-Feature-Selection.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 6](Lab-06_Simple-Linear-Regression.md) ➡️
