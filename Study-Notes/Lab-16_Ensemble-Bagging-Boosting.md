# Lab 16 — Ensemble Learning: Bagging vs Boosting

⬅️ [Lab 15](Lab-15_K-Means-Clustering.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 17](Lab-17_Text-Preprocessing-Sentiment.md) ➡️

> **Ek line me:** Ek single Decision Tree ko 2 **Bagging** (Bagging, Random Forest) aur 2 **Boosting** (AdaBoost, Gradient Boosting) models se compare karo — accuracy print + bar chart.

| Dataset | X | y | Split | Result (is code ka run) |
|---|---|---|---|---|
| `load_breast_cancer()` (569 × 30) | `data.data` | `data.target` (0 = malignant, 1 = benign) | 67 : 33, stratified | DT 90.43 · Bagging 91.49 · RF 95.21 · AdaBoost 95.21 · GB 93.62 % |

> **Source note:** Lab 16–20 lab record PDF me nahi hain; yeh repo ke `Experiment-16` wale logic pe based exam-style version hai. Repo me 12-row ka chhota `dataset.csv` (A, B, C, D, Target) tha — itne kam data pe saare models ~same aate hain, isliye yahan sklearn ka built-in dataset liya. **CSV mile toh sirf 3 lines badlo:** `df = pd.read_csv("dataset.csv")`, `X = df.iloc[:, :-1].values`, `y = df.iloc[:, -1].values` (aur `import pandas as pd`).

## 1. Program kya karta hai aur kaise

**Theory (ek table me):**

| | Bagging | Boosting |
|---|---|---|
| Training | **parallel** — har model alag random sample (bootstrap) pe | **sequential** — har naya model pichhle ki **galtiyon** pe focus |
| Combine | **voting** / average | **weighted** vote |
| Kya kam karta hai | **variance** (overfitting) | **bias** (underfitting) |
| Is lab me | `BaggingClassifier`, `RandomForestClassifier` | `AdaBoostClassifier`, `GradientBoostingClassifier` |

**Steps:**
1. **Load:** `data = load_breast_cancer()` → `X = data.data`, `y = data.target`.
2. **Split:** `train_test_split(X, y, test_size=0.33, random_state=42, stratify=y)`.
3. **Models ki list:** `[(model, "naam"), ...]` — 1 baseline + 2 bagging + 2 boosting, sab `n_estimators=20` (20 chhote models).
4. **Loop:** har model → `fit` → `predict` → `accuracy_score` → print + list me daalo.
5. **Compare:** `plt.bar(names, accuracies)` → `plt.show()`. Result: saare ensembles single tree (90.43 %) se better.

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `load_breast_cancer()` | scikit-learn | ensemble models compare karne ke liye | 1 |
| 2 | `.data / .target / .feature_names / .target_names` | scikit-learn | X, y | 7 |
| 3 | `train_test_split()` | scikit-learn | 67:33, `random_state=42`, `stratify=y` | 8 |
| 4 | `DecisionTreeClassifier()` | scikit-learn | baseline single model + Bagging ka base estimator | 1 |
| 5 | `BaggingClassifier() / RandomForestClassifier()` | scikit-learn | `n_estimators=20` — variance kam | 1 |
| 6 | `AdaBoostClassifier() / GradientBoostingClassifier()` | scikit-learn | `n_estimators=20` — bias kam | 1 |
| 7 | `.fit(X, y)` | scikit-learn | loop me har model train | 9 |
| 8 | `.predict(X)` | scikit-learn | har model ka test prediction | 8 |
| 9 | `accuracy_score()` | scikit-learn | har model ki accuracy | 4 |
| 10 | `plt.bar()` | Matplotlib | har model ki accuracy compare | 4 |
| 11 | `plt.show()` | Matplotlib | har plot ke end me | 12 |

**Optional / skip kar sakte ho:**
- `plt.ylabel(), plt.title()` — sirf sajawat (cosmetic)

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| Matplotlib | `import matplotlib.pyplot as plt` | accuracy bar chart |
| scikit-learn | `from sklearn.datasets import load_breast_cancer`<br>`from sklearn.model_selection import train_test_split`<br>`from sklearn.tree import DecisionTreeClassifier`<br>`from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier`<br>`from sklearn.metrics import accuracy_score` | data, split, 5 models, accuracy |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> L["data = load_breast_cancer()<br/>X = data.data : 569 x 30<br/>y = data.target : 0 / 1"]:::load
    L --> SP["train_test_split(test_size=0.33,<br/>random_state=42, stratify=y)"]:::prep
    SP --> ML["models = list of (model, name)"]:::model
    ML --> B0["Baseline - single model<br/>DecisionTreeClassifier(random_state=42)"]:::model
    ML --> BG["BAGGING family - parallel + voting<br/>BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=20)<br/>RandomForestClassifier(n_estimators=20)"]:::model
    ML --> BS["BOOSTING family - sequential, galti sudhaaro<br/>AdaBoostClassifier(n_estimators=20)<br/>GradientBoostingClassifier(n_estimators=20)"]:::model
    B0 & BG & BS --> F
    subgraph LP["for model, name in models"]
        F["model.fit(X_train, y_train)"]:::model --> P["y_pred = model.predict(X_test)"]:::model
        P --> A["acc = accuracy_score(y_test, y_pred) * 100<br/>print, names.append, accuracies.append"]:::eval
    end
    A --> BAR["plt.bar(names, accuracies)<br/>plt.show() : comparison chart"]:::plot
    BAR --> C{"Result<br/>saare ensembles 90.43 % wale<br/>single tree se better"}
    C --> E(["END"]):::io
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **Bagging = Bheed (parallel, vote)**, **Boosting = Baari-baari (sequential, galti sudhaar)**.
- Random Forest = Bagging + har split pe random features → bagging family.
- Saare 5 models ka API same (`fit` / `predict`) → isliye **list of tuples + for loop**. Ek model ka code likhna aata hai = paanchon ka aata hai.
- Import trick: `DecisionTreeClassifier` → `sklearn.tree`; baaki chaaron → `sklearn.ensemble`.
- `BaggingClassifier(estimator=...)` — purane sklearn (1.2 se pehle) me `base_estimator=` likhte the. Error aaye toh woh try karo.
- Repo version me graph `savefig` se save hota tha; exam me `plt.show()` kaafi hai.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load dataset (569 patients x 30 features, 2 classes) and split
data = load_breast_cancer()
X = data.data
y = data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42, stratify=y)

# Step 2: Models list -> (model, name)
models = [
    (DecisionTreeClassifier(random_state=42), "Decision Tree"),                          # baseline (single model)
    (BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=20, random_state=42), "Bagging"),
    (RandomForestClassifier(n_estimators=20, random_state=42), "Random Forest"),         # bagging family
    (AdaBoostClassifier(n_estimators=20, random_state=42), "AdaBoost"),                  # boosting family
    (GradientBoostingClassifier(n_estimators=20, random_state=42), "Gradient Boosting")  # boosting family
]

# Step 3: Har model ko train + test karo
names = []
accuracies = []
for model, name in models:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100
    print(name, "Accuracy:", round(acc, 2), "%")
    names.append(name)
    accuracies.append(acc)

# Step 4: Compare performance (bar chart)
plt.bar(names, accuracies, color=['gray', 'steelblue', 'navy', 'darkorange', 'firebrick'])
plt.ylabel("Accuracy (%)")
plt.title("Bagging vs Boosting - Performance Comparison")
plt.show()
```
</details>

---
⬅️ [Lab 15](Lab-15_K-Means-Clustering.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 17](Lab-17_Text-Preprocessing-Sentiment.md) ➡️
