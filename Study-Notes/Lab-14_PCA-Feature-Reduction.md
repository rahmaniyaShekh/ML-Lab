# Lab 14 — Feature Reduction using Principal Component Analysis (PCA)

⬅️ [Lab 13](Lab-13_SVM-ROC-AUC.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 15](Lab-15_K-Means-Clustering.md) ➡️

> **Ek line me:** IRIS ke 4 features ko 2 principal components me compress karo, dekho kitni information (variance) bachi (**95.8 %**), aur 2D graph banao.

| Dataset | Pehle | Baad me | Record result |
|---|---|---|---|
| `load_iris()` | (150, 4) | (150, 2) | PC1 = 72.96 %, PC2 = 22.85 %, total = 95.81 % |

## 1. Program kya karta hai aur kaise

1. **Load:** `iris = load_iris()` → `X`, `y`; original shape (150, 4) + feature names print.
2. **Standardize:** `X_scaled = StandardScaler().fit_transform(X)` — warna bade numbers wala feature PCA ko dominate karega.
3. **PCA:** `pca = PCA(n_components=2)` → `X_pca = pca.fit_transform(X_scaled)`.
   - PCA nayi axes (**principal components**) dhundta hai jin par data ka **spread (variance) sabse zyada** ho.
   - PC1 = sabse zyada variance wali direction, PC2 = usse kam, aur PC1 ke perpendicular.
   - Andar ke steps: standardize → covariance matrix → eigenvectors / eigenvalues → top-2 eigenvectors pe data project.
4. **Result:** `X_pca.shape` = (150, 2), pehle 5 rows print.
5. **Kitni info bachi:** `pca.explained_variance_ratio_` → [0.7296, 0.2285] → `sum(...)` = 0.958.
6. **Plot:** har class ke liye `plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1])` → setosa saaf alag, versicolor–virginica thoda overlap.

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `load_iris()` | scikit-learn | PCA ke liye 4-feature data | 4 |
| 2 | `.data / .target / .feature_names / .target_names` | scikit-learn | X, y; names print + plot legend | 7 |
| 3 | `.shape` | NumPy | (150, 4) → (150, 2): reduction ka proof | 4 |
| 4 | `StandardScaler()` | scikit-learn | PCA se pehle scaling | 6 |
| 5 | `.fit_transform(X)` | scikit-learn | scale + PCA(2) | 7 |
| 6 | `PCA()` | scikit-learn | `n_components=2` (4 → 2) | 3 |
| 7 | `explained_variance_ratio_` | scikit-learn | PC1 = 72.96 %, PC2 = 22.85 % | 2 |
| 8 | `plt.scatter()` | Matplotlib | PC1 vs PC2, class-wise | 7 |
| 9 | `plt.show()` | Matplotlib | har plot ke end me | 12 |

**Optional / skip kar sakte ho:**
- `plt.figure(), plt.xlabel(), plt.ylabel(), plt.title(), plt.legend(), plt.grid()` — sirf sajawat (cosmetic)
- `import numpy as np` — record me import hai par use nahi hota

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| Matplotlib | `import matplotlib.pyplot as plt` | PC1 vs PC2 scatter |
| scikit-learn | `from sklearn.datasets import load_iris`<br>`from sklearn.preprocessing import StandardScaler`<br>`from sklearn.decomposition import PCA` | data, scaling, PCA |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> L["iris = load_iris()<br/>X = iris.data, y = iris.target"]:::load
    L --> O["Original shape print : (150, 4)<br/>iris.feature_names"]:::load
    O --> SC["X_scaled = StandardScaler().fit_transform(X)<br/>har feature: mean 0, std 1"]:::prep
    SC --> P1["pca = PCA(n_components=2)"]:::model
    P1 --> FT["X_pca = pca.fit_transform(X_scaled)<br/>andar: covariance matrix, eigenvectors,<br/>top-2 directions pe project"]:::model
    FT --> R["Reduced shape : (150, 2)<br/>X_pca[:5] print"]:::eval
    R --> EV["pca.explained_variance_ratio_<br/>PC1 = 72.96 %, PC2 = 22.85 %<br/>sum = 95.8 % info bachi"]:::eval
    EV --> PL["Plot: for i, name in enumerate(iris.target_names)<br/>plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1])<br/>plt.show()"]:::plot
    PL --> E(["END"]):::io
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **PCA family:** Lab 14 (Iris, 2 PCs) → Lab 18 (bada data, 95 % rule) → Lab 19 (PCA vs UMAP). Teeno me **scale → PCA → fit_transform** same.
- `n_components=2` → kitne naye features chahiye.
- `explained_variance_ratio_` `_` se khatam = fit ke **baad** milta hai.
- Viva: 4 → 2 features karke bhi **~96 % information** bachi → 50 % features kam, info sirf 4 % gayi.
- `X_pca[y == i, 0]` → boolean mask: sirf class i ki rows, column 0 (PC1).
- Record me `import numpy as np` hai par use nahi hota — skip kar sakte ho.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Step 1: Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Step 2: Display original features
print("Original Feature Shape:", X.shape)
print("Original Features:")
print(iris.feature_names)

# Step 3: Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Apply PCA (4 features -> 2 principal components)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Step 5: Display reduced features
print("Reduced Feature Shape:", X_pca.shape)
print("First 5 samples after PCA:")
print(X_pca[:5])

# Step 6: Display explained variance
print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)
print("Total Variance Retained:")
print(sum(pca.explained_variance_ratio_))

# Step 7: Plot the PCA-reduced data (class-wise)
plt.figure(figsize=(8, 6))
for i, target_name in enumerate(iris.target_names):
    plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1], label=target_name)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Feature Reduction - Iris Dataset")
plt.legend()
plt.grid(True)
plt.show()
```
</details>

---
⬅️ [Lab 13](Lab-13_SVM-ROC-AUC.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 15](Lab-15_K-Means-Clustering.md) ➡️
