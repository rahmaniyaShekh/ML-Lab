# Lab 08 — Logistic Regression (LISS-III Dataset)

⬅️ [Lab 7](Lab-07_Distance-Measures.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 11](Lab-11_kNN-Classification.md) ➡️

> **Ek line me:** Satellite image (LISS-III) ke pixels ki 2 bands (B1, B2) se class (1 ya 2) predict karo — Logistic Regression se; confusion matrix + OA nikalo; train aur test dono ki **decision boundary** plot karo.

| Dataset | X | Y | Split | Record result |
|---|---|---|---|---|
| `Liss_III.csv` (400 pixels; cols: id, B1, B2, B3, B4, Target) | `iloc[:, [1, 2]]` → B1, B2 | `iloc[:, 5]` → Target 1/2 | 300 / 100 | cm `[[52, 2], [3, 43]]`, OA = 95 % |

## 1. Program kya karta hai aur kaise

1. **Load:** `pd.read_csv("Liss_III.csv")`.
2. **X, Y:** `X = iloc[:, [1, 2]].values` (Band 1, Band 2), `Y = iloc[:, 5].values` (Target).
3. **Split:** `train_test_split(test_size=0.25, random_state=0)`.
4. **Model:** `LogisticRegression(random_state=0)` → `fit` → `predict`.
   - Theory: `z = b0 + b1·x1 + b2·x2` → **sigmoid** `p = 1 / (1 + e^(−z))` → p ≥ 0.5 → ek class, warna doosri.
5. **Evaluate:** `confusion_matrix(Y_test, Y_pred)` → `[[TN, FP], [FN, TP]]` = `[[52, 2], [3, 43]]` → `OA = (52 + 43) / 100 × 100 = 95 %`.
6. **Decision boundary (Train set, phir Test set — same block):**
   1. `np.meshgrid(np.arange(min − 1, max + 1, 0.01), …)` → poore area ka grid.
   2. `np.array([X1.ravel(), X2.ravel()]).T` → grid ke saare points (N × 2).
   3. `classifier.predict(points).reshape(X1.shape)` → har grid point ki class.
   4. `plt.contourf(..., cmap=ListedColormap(('blue', 'darkorange')))` → do regions colour.
   5. `for i, j in enumerate(np.unique(Y_set))` → asli points `plt.scatter` se upar daalo.
   6. `plt.show()`.

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `pd.read_csv()` | Pandas | Liss_III.csv | 7 |
| 2 | `df.iloc[ ]` | Pandas | `[:, [1, 2]]` = Band1, Band2; `[:, 5]` = Target | 5 |
| 3 | `.values` | Pandas | iloc ka result → array (sklearn ke liye) | 5 |
| 4 | `train_test_split()` | scikit-learn | 75:25, `random_state=0` → 300 / 100 | 8 |
| 5 | `LogisticRegression()` | scikit-learn | `random_state=0`, bands → class 1/2 | 2 |
| 6 | `.fit(X, y)` | scikit-learn | logistic model train | 9 |
| 7 | `.predict(X)` | scikit-learn | test class + grid ki class (boundary) | 8 |
| 8 | `confusion_matrix()` | scikit-learn | 2×2 → OA | 5 |
| 9 | `np.meshgrid()` | NumPy | decision boundary ke liye har (x, y) combination | 2 |
| 10 | `np.arange()` | NumPy | min−1 se max+1 tak 0.01 step → grid ki ek axis | 2 |
| 11 | `np.min() / np.max()` | NumPy | `X_set[:, 0].min() - 1` … `.max() + 1` → grid ki range | 5 |
| 12 | `plt.contourf()` | Matplotlib | decision boundary: grid ko predicted class ke colour se | 2 |
| 13 | `np.array()` | NumPy | `np.array([X1.ravel(), X2.ravel()]).T` → grid ke saare (x, y) points | 4 |
| 14 | `.ravel()` | NumPy | grid X1, X2 ko flat karke points banana | 2 |
| 15 | `.T` | NumPy | (2, N) ko (N, 2) banana — har row ek grid point | 3 |
| 16 | `.reshape()` | NumPy | 1D predictions → wapas grid shape (contourf ke liye) | 2 |
| 17 | `.shape` | NumPy | `.reshape(X1.shape)` → predictions ko grid ke size me laana | 4 |
| 18 | `ListedColormap()` | Matplotlib | ('blue', 'darkorange') — 2 classes ke 2 colours | 2 |
| 19 | `np.unique()` | NumPy | classes (1, 2) pe loop → har class ke points alag colour | 2 |
| 20 | `plt.scatter()` | Matplotlib | har class ke actual points boundary ke upar | 7 |
| 21 | `plt.show()` | Matplotlib | har plot ke end me | 12 |

**Optional / skip kar sakte ho:**
- `plt.xlim(), plt.ylim(), plt.title(), plt.xlabel(), plt.ylabel(), plt.legend()` — sirf sajawat (cosmetic)
- `error = Y_pred - Y_test` — record me hai par kahin use nahi hota

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| NumPy | `import numpy as np` | meshgrid, arange, ravel, reshape, unique (boundary) |
| Pandas | `import pandas as pd` | CSV load + `iloc` |
| Matplotlib | `import matplotlib.pyplot as plt`<br>`from matplotlib.colors import ListedColormap` | contourf + scatter; 2 colours ka colormap |
| scikit-learn | `from sklearn.model_selection import train_test_split`<br>`from sklearn.linear_model import LogisticRegression`<br>`from sklearn.metrics import confusion_matrix` | split, model, evaluation |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> L["Load<br/>dataset = pd.read_csv('Liss_III.csv')<br/>400 pixels"]:::load
    L --> XY["X = iloc[:, [1, 2]].values : Band 1, Band 2<br/>Y = iloc[:, 5].values : Target 1 / 2"]:::load
    XY --> SP["train_test_split(test_size=0.25, random_state=0)<br/>300 train, 100 test"]:::prep
    SP --> M["classifier = LogisticRegression(random_state=0)<br/>sigmoid: p = 1 / (1 + e^-z)"]:::model
    M --> F["classifier.fit(X_train, Y_train)"]:::model
    F --> P["Y_pred = classifier.predict(X_test)"]:::model
    P --> CM["cm = confusion_matrix(Y_test, Y_pred)<br/>[[52, 2], [3, 43]]"]:::eval
    CM --> OA["OA = (cm[0,0] + cm[1,1]) / len(Y_test) * 100<br/>= 95 %"]:::eval
    OA --> DB
    subgraph DBT["Decision Boundary Template - pehle Train set"]
        DB["X_set, Y_set = X_train, Y_train"]:::plot --> G1["Grid<br/>X1, X2 = np.meshgrid(np.arange(min-1, max+1, 0.01), ...)"]:::plot
        G1 --> G2["Grid points<br/>np.array([X1.ravel(), X2.ravel()]).T"]:::plot
        G2 --> G3["Har grid point ki class<br/>classifier.predict(points).reshape(X1.shape)"]:::plot
        G3 --> G4["Regions colour<br/>plt.contourf(X1, X2, Z,<br/>cmap=ListedColormap(blue, darkorange))"]:::plot
        G4 --> G5["Asli points<br/>for j in np.unique(Y_set): plt.scatter(...)"]:::plot
        G5 --> G6["plt.show()"]:::plot
    end
    G6 -->|"same block, X_set = X_test"| T2["Test set ka boundary plot"]:::plot
    T2 --> E(["END"]):::io
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **Lab 8 ka plotting code = Lab 11 ka plotting code** (sirf colours/labels alag). Ek baar yaad = do lab cover. Template + har line ka matlab master sheet ke **Pattern 11** me hai.
- Boundary mantra: **grid banao → flat karo → predict → wapas grid shape → colour bharo → asli points daalo**.
- Boundary plot sirf **2 features** pe banta hai (2D) — isliye X me sirf 2 bands.
- Confusion matrix layout yaad: `[[TN, FP], [FN, TP]]` (rows = actual, columns = predicted).
- Logistic **Regression** naam hai par kaam **classification** ka hai (sigmoid → probability → class).
- Record me `error = Y_pred - Y_test` likha hai par use nahi hota — skip.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from matplotlib.colors import ListedColormap

dataset = pd.read_csv("Liss_III.csv")
X = dataset.iloc[:, [1, 2]].values      # Band 1, Band 2
Y = dataset.iloc[:, 5].values           # Target (1 / 2)
print(X)
print(Y)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=0)

classifier = LogisticRegression(random_state=0)
classifier.fit(X_train, Y_train)
Y_pred = classifier.predict(X_test)
print(Y_pred)

cm = confusion_matrix(Y_test, Y_pred)
print(cm)
print(len(Y_test))
OA = (cm[0, 0] + cm[1, 1]) / len(Y_test) * 100
print('OA:', OA, '%')

# Visualising the Training set results (decision boundary)
X_set, Y_set = X_train, Y_train
X1, X2 = np.meshgrid(np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
                     np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01))
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha=0.75, cmap=ListedColormap(('blue', 'darkorange')))
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
for i, j in enumerate(np.unique(Y_set)):
    plt.scatter(X_set[Y_set == j, 0], X_set[Y_set == j, 1],
                c=ListedColormap(('blue', 'darkorange'))(i), label=j)
plt.title('Logistic Regression (Training set)')
plt.xlabel('Band 1')
plt.ylabel('Band 2')
plt.legend()
plt.show()

# Visualising the Test set results (same block, only X_set/Y_set changed)
X_set, Y_set = X_test, Y_test
X1, X2 = np.meshgrid(np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
                     np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01))
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha=0.75, cmap=ListedColormap(('blue', 'darkorange')))
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
for i, j in enumerate(np.unique(Y_set)):
    plt.scatter(X_set[Y_set == j, 0], X_set[Y_set == j, 1],
                c=ListedColormap(('blue', 'darkorange'))(i), label=j)
plt.title('Logistic Regression (Test set)')
plt.xlabel('Band 1')
plt.ylabel('Band 2')
plt.legend()
plt.show()
```
</details>

---
⬅️ [Lab 7](Lab-07_Distance-Measures.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 11](Lab-11_kNN-Classification.md) ➡️
