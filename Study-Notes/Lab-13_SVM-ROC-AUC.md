# Lab 13 — Support Vector Machine + Accuracy, AUC, ROC Curve

⬅️ [Lab 12](Lab-12_Naive-Bayes.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 14](Lab-14_PCA-Feature-Reduction.md) ➡️

> **Ek line me:** IRIS pe SVM (RBF kernel) train karo; accuracy, macro-average **AUC** (One-vs-Rest) nikalo aur har class ka **ROC curve** plot karo.

| Dataset | X | y | Split | Record result |
|---|---|---|---|---|
| `load_iris()` (150 × 4, 3 classes) | `iris.data` (scaled) | `iris.target` | 120 / 30, stratified | Accuracy 96.67 %, macro AUC 0.9967 |

## 1. Program kya karta hai aur kaise

1. **Load + split:** Lab 12 jaisa — `load_iris()` → `train_test_split(test_size=0.2, random_state=42, stratify=y)`.
2. **Scale:** `scaler = StandardScaler()` → `X_train = scaler.fit_transform(X_train)`, `X_test = scaler.transform(X_test)` (SVM distance/margin pe chalta hai → scaling zaroori).
3. **Model:** `SVC(kernel="rbf", probability=True, random_state=42)` → `fit`.
   - SVM = classes ke beech **sabse chauda gap (max margin)** wali boundary dhundta hai.
   - **RBF kernel** = curved (non-linear) boundary bana sakta hai.
   - `probability=True` → `predict_proba` use kar sakein (ROC ke liye zaroori).
4. **Accuracy:** `predict` → `accuracy_score` → 96.67 %.
5. **AUC (One-vs-Rest):**
   - `y_test_bin = label_binarize(y_test, classes=[0, 1, 2])` → har class ka alag 0/1 column (30 × 3).
   - `y_prob = model.predict_proba(X_test)` → har class ki probability (30 × 3).
   - `roc_auc_score(y_test_bin, y_prob, average="macro", multi_class="ovr")` → 0.9967.
6. **ROC curves:** `for i in range(3)`: `fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])` → `auc(fpr, tpr)` → `plt.plot(fpr, tpr)`. Phir diagonal `plt.plot([0, 1], [0, 1], '--')` = random classifier. `plt.show()`.

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `load_iris()` | scikit-learn | classification data | 4 |
| 2 | `.data / .target / .feature_names / .target_names` | scikit-learn | X, y; `.target_names` ROC labels ke liye | 7 |
| 3 | `train_test_split()` | scikit-learn | 80:20, `random_state=42`, `stratify=y` | 8 |
| 4 | `StandardScaler()` | scikit-learn | SVM se pehle scaling | 6 |
| 5 | `.fit_transform(X)` | scikit-learn | X_train scale | 7 |
| 6 | `.transform(X)` | scikit-learn | X_test ko train ke mean/std se scale | 3 |
| 7 | `SVC()` | scikit-learn | `kernel='rbf', probability=True` (predict_proba ke liye zaroori) | 1 |
| 8 | `.fit(X, y)` | scikit-learn | SVM train | 9 |
| 9 | `.predict(X)` | scikit-learn | test class | 8 |
| 10 | `accuracy_score()` | scikit-learn | accuracy (96.67 %) | 4 |
| 11 | `label_binarize()` | scikit-learn | y (0, 1, 2) → 3 columns, ROC/AUC (One-vs-Rest) ke liye | 1 |
| 12 | `.predict_proba(X)` | scikit-learn | ROC / AUC ke liye scores | 1 |
| 13 | `roc_auc_score()` | scikit-learn | `average='macro', multi_class='ovr'` → 0.9967 | 1 |
| 14 | `roc_curve()` | scikit-learn | har class ka ROC curve | 1 |
| 15 | `auc()` | scikit-learn | har class ka AUC (legend me) | 1 |
| 16 | `plt.plot()` | Matplotlib | har class ka ROC curve + diagonal random line | 6 |
| 17 | `plt.show()` | Matplotlib | har plot ke end me | 12 |

**Optional / skip kar sakte ho:**
- `plt.figure(), plt.xlabel(), plt.ylabel(), plt.title(), plt.legend(), plt.grid(), plt.tight_layout()` — sirf sajawat (cosmetic)

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| Matplotlib | `import matplotlib.pyplot as plt` | ROC curves |
| scikit-learn | `from sklearn.datasets import load_iris`<br>`from sklearn.model_selection import train_test_split`<br>`from sklearn.preprocessing import StandardScaler, label_binarize`<br>`from sklearn.svm import SVC`<br>`from sklearn.metrics import accuracy_score, roc_curve, auc, roc_auc_score` | data, split, scaling, one-hot, SVM, metrics |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> L["iris = load_iris()<br/>X = iris.data, y = iris.target"]:::load
    L --> SP["train_test_split(test_size=0.2,<br/>random_state=42, stratify=y)"]:::prep
    SP --> SC["scaler = StandardScaler()<br/>X_train = scaler.fit_transform(X_train)<br/>X_test = scaler.transform(X_test)"]:::prep
    SC --> M["model = SVC(kernel='rbf', probability=True,<br/>random_state=42)"]:::model
    M --> F["model.fit(X_train, y_train)<br/>max-margin boundary seekho"]:::model
    F --> P["y_pred = model.predict(X_test)"]:::model
    P --> ACC["accuracy_score(y_test, y_pred)<br/>96.67 %"]:::eval
    F --> PB["y_prob = model.predict_proba(X_test)<br/>har class ki probability : 30 x 3"]:::model
    SP --> BIN["y_test_bin = label_binarize(y_test, classes=[0, 1, 2])<br/>one-hot : 30 x 3"]:::prep
    PB & BIN --> AUC["roc_auc_score(y_test_bin, y_prob,<br/>average='macro', multi_class='ovr')<br/>= 0.9967"]:::eval
    AUC --> R1
    subgraph RL["ROC loop: for i in range(3) - har class vs baaki"]
        R1["fpr, tpr, thr = roc_curve(y_test_bin[:, i], y_prob[:, i])"]:::eval --> R2["class_auc = auc(fpr, tpr)"]:::eval
        R2 --> R3["plt.plot(fpr, tpr, label = class name + AUC)"]:::plot
    end
    R3 --> DG["plt.plot([0, 1], [0, 1], linestyle='--')<br/>random classifier line"]:::plot
    DG --> SH["plt.show()"]:::plot
    ACC --> E(["END"]):::io
    SH --> E
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- ⚠️ `probability=True` **bhool gaye toh `predict_proba` error dega** — sabse common galti.
- ROC graph: **x = FPR, y = TPR**. Curve jitna **upar-left** kone ki taraf, utna achha. AUC = 1 perfect, 0.5 = random (diagonal line).
- `roc_curve` sirf binary samajhta hai → isliye `label_binarize` se har class ko "yeh class vs baaki" (One-vs-Rest) banaya.
- 3 AUC functions ka farq: `roc_curve` → points, `auc` → un points ka area, `roc_auc_score` → seedha final number.
- Load + split part = Lab 12 copy. Scaling part = Lab 11 copy.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_curve, auc, roc_auc_score

# Step 1: Load and Split the Dataset
iris = load_iris()
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Step 2: Standardize the Features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 3: Train the SVM Classifier
model = SVC(kernel="rbf", probability=True, random_state=42)
model.fit(X_train, y_train)

# Step 4: Evaluate the Model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Accuracy: {:.2f}%".format(accuracy * 100))

# Multiclass AUC using One-vs-Rest
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
y_prob = model.predict_proba(X_test)
auc_score = roc_auc_score(y_test_bin, y_prob, average="macro", multi_class="ovr")
print("Macro-average AUC: {:.4f}".format(auc_score))

# Step 5: Plot ROC Curves (one per class)
class_names = iris.target_names
plt.figure(figsize=(8, 6))
for i in range(3):
    fpr, tpr, thresholds = roc_curve(y_test_bin[:, i], y_prob[:, i])
    class_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label="{} (AUC = {:.2f})".format(class_names[i], class_auc))

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - SVM on Iris Dataset")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.show()
```
</details>

---
⬅️ [Lab 12](Lab-12_Naive-Bayes.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 14](Lab-14_PCA-Feature-Reduction.md) ➡️
