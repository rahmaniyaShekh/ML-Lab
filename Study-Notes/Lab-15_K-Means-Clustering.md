# Lab 15 — K-Means Clustering (varying K)

⬅️ [Lab 14](Lab-14_PCA-Feature-Reduction.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 16](Lab-16_Ensemble-Bagging-Boosting.md) ➡️

> **Ek line me:** LISS-III pixels (Band_2, Band_3) ko **bina label ke** K = 2 groups me baanto, centroids ke saath plot karo, asli classes se compare karo (OA), aur K = 2, 3, 4, 5 karke dekho output kaise badalta hai.

| Dataset | X | True labels | Result |
|---|---|---|---|
| `Liss_III.csv` (400 pixels) | `iloc[:, [2, 3]]` → Band_2, Band_3 | `iloc[:, 5]` → Target 1/2 (sirf compare ke liye) | cm `[[196, 3], [6, 195]]`, OA = **97.75 %** (fix ke baad) |

## 1. Program kya karta hai aur kaise

1. **Load:** `read_csv` → `X = iloc[:, [2, 3]].values`, `y_test = iloc[:, 5].values`.
   - Clustering **unsupervised** hai → model ko y nahi diya jata; y sirf baad me check karne ke liye.
2. **Model:** `KMeans(n_clusters=2, init='k-means++', random_state=42)` → `y_pred = kmeans.fit_predict(X)` (labels 0 / 1).
   - **Algorithm:** (1) K centroids chuno (k-means++ = smart, door-door) → (2) har point ko nearest centroid ke group me daalo → (3) har centroid = apne group ka mean → (4) step 2–3 repeat jab tak centroids hilna band na karein.
3. **Plot:** cluster 0 red, cluster 1 blue, `kmeans.cluster_centers_` bade purple dots.
4. **Compare:** `confusion_matrix(y_test, y_pred + 1)` → OA = (196 + 195) / 400 = **97.75 %**.
5. **Varying K (aim ka hissa):** `for k in [2, 3, 4, 5]` → `KMeans(n_clusters=k)` → `fit_predict` → `inertia_` print + scatter.

| K | Inertia (WCSS) |
|---|---|
| 2 | 33639 |
| 3 | 23574 |
| 4 | 17481 |
| 5 | 15388 |

→ K badhao toh inertia hamesha ghatta hai; jahan girna **achanak dheema** ho jaye (yahan K ≈ 3–4) = **elbow** = achha K. Data me asli 2 classes hain, isliye K = 2 se compare kiya.

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `pd.read_csv()` | Pandas | Liss_III.csv | 7 |
| 2 | `df.iloc[ ]` | Pandas | `[:, [2, 3]]` = Band_2, Band_3; `[:, 5]` = Target | 5 |
| 3 | `.values` | Pandas | iloc ka result → array (sklearn ke liye) | 5 |
| 4 | `KMeans()` | scikit-learn | `n_clusters=2, init='k-means++'` + K = 2…5 loop | 1 |
| 5 | `.fit_predict(X)` | scikit-learn | har pixel ka cluster number (0, 1, …) | 1 |
| 6 | `plt.scatter()` | Matplotlib | clusters (red / blue) + centroids (bade purple) | 7 |
| 7 | `cluster_centers_` | scikit-learn | centroids plot karna | 1 |
| 8 | `plt.show()` | Matplotlib | har plot ke end me | 12 |
| 9 | `confusion_matrix()` | scikit-learn | clusters vs true classes (labels +1 karke) → OA | 5 |
| 10 | `inertia_` | scikit-learn | K badhao → inertia ghatega; elbow se best K | 1 |

**Optional / skip kar sakte ho:**
- `plt.title(), plt.xlabel(), plt.ylabel(), plt.legend()` — sirf sajawat (cosmetic)

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| Pandas | `import pandas as pd` | CSV load + `iloc` |
| Matplotlib | `import matplotlib.pyplot as plt` | clusters + centroids plot |
| scikit-learn | `from sklearn.cluster import KMeans`<br>`from sklearn.metrics import confusion_matrix` | clustering + comparison |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> L["Load<br/>dataset = pd.read_csv('Liss_III.csv')"]:::load
    L --> XY["X = iloc[:, [2, 3]].values : Band_2, Band_3<br/>y_test = iloc[:, 5].values : true class, sirf compare ke liye"]:::load
    XY --> M["kmeans = KMeans(n_clusters=2, init='k-means++',<br/>random_state=42)"]:::model
    M --> K1
    subgraph KM["kmeans.fit_predict(X) ke andar"]
        K1["K centroids chuno - k-means++"]:::model --> K2["Har point ko nearest centroid assign"]:::model
        K2 --> K3["Centroid = apne cluster ka mean"]:::model
        K3 -->|"jab tak centroid badle, repeat"| K2
    end
    K3 --> YP["y_pred = cluster labels 0 / 1"]:::model
    YP --> PL["Plot<br/>scatter X[y_pred == 0] red, X[y_pred == 1] blue<br/>scatter kmeans.cluster_centers_ purple, s=300<br/>plt.show()"]:::plot
    YP --> CM["cm = confusion_matrix(y_test, y_pred + 1)<br/>+1 kyunki classes 1/2, clusters 0/1"]:::eval
    CM --> OA["OA = (cm[0,0] + cm[1,1]) / len(y_test) * 100<br/>= 97.75 %"]:::eval
    OA --> VK["Varying K: for k in [2, 3, 4, 5]<br/>labels = KMeans(n_clusters=k).fit_predict(X)<br/>print km.inertia_ + scatter(c=labels, cmap)"]:::eval
    VK --> EL{"Inertia ka girna kahan<br/>dheema hua? = Elbow K"}
    EL --> E(["END"]):::io
    PL --> E
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- ⚠️ **Record ka bug:** `confusion_matrix(y_test, y_pred)` me y_test = **1/2** aur y_pred = **0/1** → 3×3 matrix bana aur **OA = 0.75 %** (galat). Fix: `y_pred + 1`. Agar fir bhi OA bahut kam (~2 %) aaye toh cluster numbering ulti hai → `2 - y_pred` use karo.
- ⚠️ Aim me "**varying values of K**" maanga hai, record me sirf K = 2 tha → loop `[ADDED]` kiya hai.
- **fit_predict vs fit_transform:** clustering me **labels** chahiye → `fit_predict`; PCA / scaler me **naya data** chahiye → `fit_transform`.
- `init='k-means++'` → centroids smartly door-door chune jaate hain (fast + better result).
- `inertia_` = har point ka apne centroid se distance² ka total (WCSS). Kam = tight clusters.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix

# Importing the dataset
dataset = pd.read_csv('Liss_III.csv')
X = dataset.iloc[:, [2, 3]].values      # Band_2, Band_3
y_test = dataset.iloc[:, 5].values      # true class (1 / 2) - sirf compare karne ke liye
print(X[:20])

# Fitting K-Means (K = 2)
kmeans = KMeans(n_clusters=2, init='k-means++', random_state=42)
y_pred = kmeans.fit_predict(X)          # cluster labels 0 / 1
print(y_pred)

# Visualising the clusters + centroids
plt.scatter(X[y_pred == 0, 0], X[y_pred == 0, 1], s=100, c='red', label='Cluster 1')
plt.scatter(X[y_pred == 1, 0], X[y_pred == 1, 1], s=100, c='blue', label='Cluster 2')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=300, c='purple', alpha=0.7, label='Centroids')
plt.title('K-Means clustering')
plt.xlabel('Band_2')
plt.ylabel('Band_3')
plt.legend()
plt.show()

# Confusion Matrix  [FIXED: clusters 0/1 ko classes 1/2 se match karne ke liye +1]
cm = confusion_matrix(y_test, y_pred + 1)
print(cm)
OA = (cm[0, 0] + cm[1, 1]) / len(y_test) * 100
print('OA :', OA, '%')

# Varying values of K  [ADDED - aim me maanga hai]
for k in [2, 3, 4, 5]:
    km = KMeans(n_clusters=k, init='k-means++', random_state=42)
    labels = km.fit_predict(X)
    print("K =", k, " Inertia (WCSS) =", km.inertia_)
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='rainbow')
    plt.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], s=300, c='black')
    plt.title('K-Means with K = ' + str(k))
    plt.show()
```
</details>

---
⬅️ [Lab 14](Lab-14_PCA-Feature-Reduction.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 16](Lab-16_Ensemble-Bagging-Boosting.md) ➡️
