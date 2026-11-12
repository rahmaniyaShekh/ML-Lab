# Lab 12 — Naive Bayesian Classifier

⬅️ [Lab 11](Lab-11_kNN-Classification.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 13](Lab-13_SVM-ROC-AUC.md) ➡️

> **Ek line me:** IRIS pe Gaussian Naive Bayes train karo aur accuracy, precision, recall (+ confusion matrix, classification report) nikalo.

| Dataset | X | y | Split | Record result |
|---|---|---|---|---|
| `load_iris()` (150 × 4, 3 classes) | `iris.data` | `iris.target` (0, 1, 2) | 120 / 30, stratified | Acc 96.67 %, Precision 0.9697, Recall 0.9667 |

## 1. Program kya karta hai aur kaise

1. **Load:** `iris = load_iris()` → `X = iris.data`, `y = iris.target`; feature names + class names print.
2. **Split:** `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` → 120 / 30.
3. **Model:** `GaussianNB()` → `fit(X_train, y_train)`.
   - **Bayes theorem:** P(class | x) ∝ P(x | class) × P(class).
   - **Naive** = maan lo saare features ek-doosre se independent hain.
   - **Gaussian** = har class me har feature normal (bell curve) distribution follow karta hai → model har class ka **mean aur variance** seekhta hai.
4. **Predict:** jis class ki probability sabse zyada, wahi answer.
5. **Evaluate:**

| Metric | Matlab | Code | Record |
|---|---|---|---|
| Accuracy | sahi / total | `accuracy_score(y_test, y_pred)` | 96.67 % |
| Precision | jitne "haan" bole, unme kitne sahi = TP / (TP + FP) | `precision_score(..., average="macro", zero_division=0)` | 0.9697 |
| Recall | jitne asli "haan", unme kitne pakde = TP / (TP + FN) | `recall_score(..., average="macro", zero_division=0)` | 0.9667 |
| Confusion matrix | 3 × 3 | `confusion_matrix(y_test, y_pred)` | `[[10,0,0],[0,9,1],[0,0,10]]` |
| Report | har class ka precision / recall / f1 / support | `classification_report(..., target_names=iris.target_names)` | — |

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `load_iris()` | scikit-learn | classification data | 4 |
| 2 | `.data / .target / .feature_names / .target_names` | scikit-learn | X, y + feature/class names print | 7 |
| 3 | `train_test_split()` | scikit-learn | 80:20, `random_state=42`, `stratify=y` | 8 |
| 4 | `GaussianNB()` | scikit-learn | Iris classify | 1 |
| 5 | `.fit(X, y)` | scikit-learn | Naive Bayes train | 9 |
| 6 | `.predict(X)` | scikit-learn | test class | 8 |
| 7 | `accuracy_score()` | scikit-learn | accuracy (96.67 %) | 4 |
| 8 | `precision_score() / recall_score()` | scikit-learn | `average='macro'` (3 classes ka average), `zero_division=0` | 1 |
| 9 | `confusion_matrix()` | scikit-learn | 3×3 print | 5 |
| 10 | `classification_report()` | scikit-learn | `target_names=iris.target_names` | 1 |

**Optional / skip kar sakte ho:**
- Kuch nahi — is program ki har library call zaroori hai.

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| scikit-learn | `from sklearn.datasets import load_iris`<br>`from sklearn.model_selection import train_test_split`<br>`from sklearn.naive_bayes import GaussianNB`<br>`from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report, confusion_matrix` | poora lab sirf sklearn se — NumPy / Pandas / Matplotlib ki zaroorat nahi |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> L["iris = load_iris()<br/>X = iris.data : 150 x 4<br/>y = iris.target : 0, 1, 2<br/>feature_names, target_names print"]:::load
    L --> SP["train_test_split(X, y, test_size=0.2,<br/>random_state=42, stratify=y)<br/>120 train, 30 test"]:::prep
    SP --> M["model = GaussianNB()<br/>har class ka mean aur variance seekhega"]:::model
    M --> F["model.fit(X_train, y_train)"]:::model
    F --> P["y_pred = model.predict(X_test)<br/>sabse zyada P(class given x) wali class"]:::model
    P --> A["accuracy_score(y_test, y_pred)<br/>96.67 %"]:::eval
    P --> PR["precision_score(average='macro') = 0.9697<br/>recall_score(average='macro') = 0.9667"]:::eval
    P --> CM["confusion_matrix(y_test, y_pred)<br/>3 x 3, sirf 1 galti"]:::eval
    P --> CR["classification_report(target_names=...)<br/>har class: precision, recall, f1, support"]:::eval
    A & PR & CM & CR --> E(["END"]):::io
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **Lab 7, 12, 13, 14 ki shuruaat same:** `iris = load_iris()` → `X = iris.data` → `y = iris.target`. Lab 12 aur 13 ka split bhi word-to-word same (`0.2, 42, stratify=y`).
- `average="macro"` → 3 classes ke precision/recall ka **simple average**. Binary (2 class) me iski zaroorat nahi.
- `zero_division=0` → kisi class ka ek bhi prediction na ho toh warning ki jagah 0.
- **Precision vs Recall** yaad: Precision = "mera 'haan' kitna bharosemand", Recall = "asli 'haan' me se kitne pakde".
- Naive Bayes **fast** hai aur kam data pe bhi achha chalta hai.
- Saare metric functions ka order: `(y_test, y_pred)`.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report, confusion_matrix

# Load the Iris Dataset
iris = load_iris()
X = iris.data
y = iris.target
print("Total number of samples:", len(X))
print("Features:", iris.feature_names)
print("Classes:", iris.target_names)

# Split the Dataset (80 : 20, stratified)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Initialize and Train the Naive Bayes Classifier
model = GaussianNB()
model.fit(X_train, y_train)

# Predict and Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
recall = recall_score(y_test, y_pred, average="macro", zero_division=0)

print("Accuracy:  {:.2f}%".format(accuracy * 100))
print("Precision: {:.4f}".format(precision))
print("Recall:    {:.4f}".format(recall))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names, zero_division=0))
```
</details>

---
⬅️ [Lab 11](Lab-11_kNN-Classification.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 13](Lab-13_SVM-ROC-AUC.md) ➡️
