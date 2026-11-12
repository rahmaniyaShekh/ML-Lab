# Lab 11 — k-Nearest Neighbour (kNN) Classification

⬅️ [Lab 8](Lab-08_Logistic-Regression.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 12](Lab-12_Naive-Bayes.md) ➡️

> **Ek line me:** User ki Age aur Salary se predict karo ki woh product kharidega (1) ya nahi (0) — kNN (k = 11) se; **correct / wrong predictions**, confusion matrix ke parameters (TN, FP, FN, TP) aur OA print karo; decision boundary plot karo.

| Dataset | X | y | Split | Record result |
|---|---|---|---|---|
| `Social_Network_Ads.csv` (400 users; cols: User ID, Gender, Age, EstimatedSalary, Purchased) | `iloc[:, [2, 3]]` → Age, Salary | `iloc[:, 4]` → Purchased 0/1 | 300 / 100 | cm `[[65, 3], [8, 24]]`, OA = 89 % |

## 1. Program kya karta hai aur kaise

1. **Load + X, y:** `read_csv` → `X = iloc[:, [2, 3]].values`, `y = iloc[:, 4].values`.
2. **Split:** `train_test_split(test_size=0.25, random_state=0)`.
3. **Model:** `KNeighborsClassifier(n_neighbors=11, metric='minkowski', p=2)`
   - `p = 2` → Minkowski ka Euclidean roop (Lab 7 yaad karo).
   - Naye point ke liye: training data ke **11 sabse paas wale points** dhundo → unme jo class zyada → wahi answer (**majority vote**).
   - `fit` me kNN kuch "seekhta" nahi, bas data yaad rakhta hai (**lazy learner**).
4. **Predict + check:**
   - `(y_pred == y_test).sum()` → **correct**, `(y_pred != y_test).sum()` → **wrong**.
   - `cm = confusion_matrix(y_test, y_pred)` → `tn, fp, fn, tp = cm.ravel()`.
   - `OA = (cm[0,0] + cm[1,1]) / len(y_test) * 100`.
5. **Scaling (plot ke liye):** `StandardScaler` → train pe `fit_transform`, test pe `transform` → model dobara `fit`.
6. **Decision boundary:** Lab 8 wala same template (red / green colours) — train set, phir test set.

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `pd.read_csv()` | Pandas | Social_Network_Ads.csv | 7 |
| 2 | `df.iloc[ ]` | Pandas | `[:, [2, 3]]` = Age, Salary; `[:, 4]` = Purchased | 5 |
| 3 | `.values` | Pandas | iloc ka result → array (sklearn ke liye) | 5 |
| 4 | `train_test_split()` | scikit-learn | 75:25, `random_state=0` → 300 / 100 | 8 |
| 5 | `KNeighborsClassifier()` | scikit-learn | `n_neighbors=11, metric='minkowski', p=2` (p=2 = Euclidean) | 1 |
| 6 | `.fit(X, y)` | scikit-learn | kNN train (2 baar: unscaled + scaled) | 9 |
| 7 | `.predict(X)` | scikit-learn | test class + grid ki class (boundary) | 8 |
| 8 | `np.sum()` | NumPy | `(y_pred == y_test).sum()` → correct predictions ginna | 2 |
| 9 | `confusion_matrix()` | scikit-learn | 2×2 → TN, FP, FN, TP + OA | 5 |
| 10 | `.ravel()` | NumPy | grid flat karna + `cm.ravel()` → tn, fp, fn, tp nikalna | 2 |
| 11 | `StandardScaler()` | scikit-learn | Age vs Salary ek scale pe (boundary plot) | 6 |
| 12 | `.fit_transform(X)` | scikit-learn | X_train scale | 7 |
| 13 | `.transform(X)` | scikit-learn | X_test ko train ke mean/std se scale | 3 |
| 14 | `np.meshgrid()` | NumPy | decision boundary ke liye har (x, y) combination | 2 |
| 15 | `np.arange()` | NumPy | min−1 se max+1 tak 0.01 step → grid ki ek axis | 2 |
| 16 | `np.min() / np.max()` | NumPy | `X_set[:, 0].min() - 1` … `.max() + 1` → grid ki range | 5 |
| 17 | `plt.contourf()` | Matplotlib | decision boundary: grid ko predicted class ke colour se | 2 |
| 18 | `np.array()` | NumPy | `np.array([X1.ravel(), X2.ravel()]).T` → grid ke saare (x, y) points | 4 |
| 19 | `.T` | NumPy | (2, N) ko (N, 2) banana — har row ek grid point | 3 |
| 20 | `.reshape()` | NumPy | 1D predictions → wapas grid shape (contourf ke liye) | 2 |
| 21 | `.shape` | NumPy | `.reshape(X1.shape)` → predictions ko grid ke size me laana | 4 |
| 22 | `ListedColormap()` | Matplotlib | ('red', 'green') — 2 classes ke 2 colours | 2 |
| 23 | `np.unique()` | NumPy | classes (0, 1) pe loop → har class ke points alag colour | 2 |
| 24 | `plt.scatter()` | Matplotlib | har class ke actual points boundary ke upar | 7 |
| 25 | `plt.show()` | Matplotlib | har plot ke end me | 12 |

**Optional / skip kar sakte ho:**
- `plt.xlim(), plt.ylim(), plt.title(), plt.xlabel(), plt.ylabel(), plt.legend()` — sirf sajawat (cosmetic)
- `import sklearn as sk` — record me hai par faltu

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| NumPy | `import numpy as np` | boundary grid (meshgrid, arange, ravel, reshape, unique) + correct/wrong count |
| Pandas | `import pandas as pd` | CSV load + `iloc` |
| Matplotlib | `import matplotlib.pyplot as plt`<br>`from matplotlib.colors import ListedColormap` | contourf + scatter |
| scikit-learn | `from sklearn.model_selection import train_test_split`<br>`from sklearn.neighbors import KNeighborsClassifier`<br>`from sklearn.metrics import confusion_matrix`<br>`from sklearn.preprocessing import StandardScaler` | split, kNN, cm, scaling |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> L["Load<br/>dataset = pd.read_csv('Social_Network_Ads.csv')<br/>400 users"]:::load
    L --> XY["X = iloc[:, [2, 3]].values : Age, EstimatedSalary<br/>y = iloc[:, 4].values : Purchased 0 / 1"]:::load
    XY --> SP["train_test_split(test_size=0.25, random_state=0)<br/>300 train, 100 test"]:::prep
    SP --> M["classifier = KNeighborsClassifier(n_neighbors=11,<br/>metric='minkowski', p=2)<br/>p=2 matlab Euclidean distance"]:::model
    M --> F["classifier.fit(X_train, y_train)<br/>kNN bas data yaad rakhta hai - lazy learner"]:::model
    F --> P["y_pred = classifier.predict(X_test)<br/>har test point: 11 nearest neighbours ka majority vote"]:::model
    P --> CW["Correct vs Wrong<br/>(y_pred == y_test).sum()<br/>(y_pred != y_test).sum()"]:::eval
    CW --> CM["cm = confusion_matrix(y_test, y_pred)<br/>tn, fp, fn, tp = cm.ravel()"]:::eval
    CM --> OA["OA = (cm[0,0] + cm[1,1]) / len(y_test) * 100<br/>record: 89 %"]:::eval
    OA --> SC["Scaling<br/>sc = StandardScaler()<br/>X_train = sc.fit_transform(X_train)<br/>X_test = sc.transform(X_test)"]:::prep
    SC --> RF["classifier.fit(X_train, y_train)<br/>scaled data pe dobara train"]:::model
    RF --> V1["Decision boundary - Train set<br/>meshgrid, ravel, predict, reshape,<br/>contourf + scatter (red / green), plt.show()"]:::plot
    V1 --> V2["Decision boundary - Test set<br/>same block, X_set = X_test"]:::plot
    V2 --> E(["END"]):::io
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **kNN = "jaisi sangat waisi rangat"** — paas ke 11 log jo kare, wahi tum.
- k hamesha **odd** rakho (11) → 2 classes me tie nahi hoga.
- **Scaling kyun?** Age ~ 18–60, Salary ~ 15,000–1,50,000 → distance me salary hi dominate karegi. Plot ke liye bhi zaroori: unscaled salary pe `step=0.01` ka grid crore points ka ban jata (memory crash).
- Train pe `fit_transform`, test pe sirf `transform` (test ka data model "dekhe" nahi).
- `cm.ravel()` ka order: **tn, fp, fn, tp**.
- **Record vs yahan:** record me OA scaling se **pehle** nikala gaya (89 %) aur sirf `y_pred`, `y_test` print kiye the. Aim me "correct aur wrong predictions + confusion matrix ke parameters" maanga hai, isliye `# [ADDED]` comment wali lines jodi hain (correct/wrong count, `tn, fp, fn, tp`).

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import ListedColormap

# Importing the dataset
dataset = pd.read_csv('Social_Network_Ads.csv')
X = dataset.iloc[:, [2, 3]].values      # Age, EstimatedSalary
y = dataset.iloc[:, 4].values           # Purchased (0 / 1)
print(X)
print(y)

# Splitting into Training set and Test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Fitting K-NN to the Training set
classifier = KNeighborsClassifier(n_neighbors=11, metric='minkowski', p=2)
classifier.fit(X_train, y_train)

# Predicting the Test set results
y_pred = classifier.predict(X_test)
print(y_pred)
print(y_test)

# Correct and wrong predictions  [ADDED - aim me maanga hai]
print("Correct predictions:", (y_pred == y_test).sum())
print("Wrong predictions:", (y_pred != y_test).sum())

# Confusion Matrix + its parameters
cm = confusion_matrix(y_test, y_pred)
print(cm)
tn, fp, fn, tp = cm.ravel()             # [ADDED] TN, FP, FN, TP
print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)
Error = y_pred - y_test
OA = (cm[0, 0] + cm[1, 1]) / len(y_test) * 100
print('OA :', OA, '%')

# Feature Scaling (visualisation ke liye) and retrain
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)
classifier.fit(X_train, y_train)

# Visualising the Training set results
X_set, y_set = X_train, y_train
X1, X2 = np.meshgrid(np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
                     np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01))
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha=0.75, cmap=ListedColormap(('red', 'green')))
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c=ListedColormap(('red', 'green'))(i), label=j)
plt.title('K-NN (Training set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()

# Visualising the Test set results
X_set, y_set = X_test, y_test
X1, X2 = np.meshgrid(np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
                     np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01))
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha=0.75, cmap=ListedColormap(('red', 'green')))
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c=ListedColormap(('red', 'green'))(i), label=j)
plt.title('K-NN (Test set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()
```
</details>

---
⬅️ [Lab 8](Lab-08_Logistic-Regression.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 12](Lab-12_Naive-Bayes.md) ➡️
