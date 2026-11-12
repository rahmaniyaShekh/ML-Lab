# 📋 Functions Master Sheet — ML Lab (17 labs)

> **Labs covered:** 1, 2, 3, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20
> **Sirf library functions** (NumPy, Pandas, Matplotlib, scikit-learn, UMAP + `statistics`/`re`). Core Python (`print`, `len`, `range`, `max` …) nahi hain.
> **Sirf essential:** jo function hata do toh program ka koi result / graph nahi banega. Sajawat wale (`title`, `xlabel`, `legend` …) alag list me (**Section E**, neeche) hain.

[🏠 Index](README.md)

**Kaise padhein:** pehle **Section A (Patterns)** — yahi poore lab ka DNA hai. Phir **Section B (Top 25)**. Full table (Section D) ko dictionary ki tarah use karo — jab kisi lab me koi function samajh na aaye, yahan dekho.

| Column | Matlab |
|---|---|
| **Labs** | kin labs me use hua |
| **Freq** | 17 me se kitne labs me (jitna zyada, utna pehle yaad karo) |
| **Useful** | ⭐⭐⭐⭐⭐ = har jagah kaam aata hai / exam me pakka · ⭐ = sirf ek khaas lab ke liye |

---

## A. 🔑 Patterns — yeh 10 cheezein yaad, toh aadha code yaad

### Pattern 1 — Teen short naam (har lab ki pehli 3 lines)
```python
import numpy as np               # np  → numbers / arrays / maths
import pandas as pd              # pd  → tables (CSV)
import matplotlib.pyplot as plt  # plt → graphs
```

### Pattern 2 — Naam dekh ke pehchano: Class hai ya function?
| Naam ka style | Matlab | Kaise use karo | Examples |
|---|---|---|---|
| **CamelCase** | Class (machine) | pehle object banao: `obj = Name(params)` | `StandardScaler`, `KMeans`, `PCA`, `SVC`, `LinearRegression` |
| **snake_case** | Function | seedha call: `result = name(args)` | `train_test_split`, `confusion_matrix`, `accuracy_score`, `load_iris` |
| **`_` pe khatam** | fit ke **baad** milne wala result | `obj.name_` | `explained_variance_ratio_`, `cluster_centers_`, `inertia_` |

### Pattern 3 — sklearn ka ek hi niyam: **banao → fit → predict / transform**
```python
obj = ClassName(params)      # 1. object banao
obj.fit(X_train, y_train)    # 2. seekho
obj.predict(X_test)          # 3a. MODEL ho toh → answer (class / value)
obj.transform(X)             # 3b. SCALER / PCA / TF-IDF ho toh → naya data
```
| Kya chahiye | Method | Labs |
|---|---|---|
| Model train karke answer | `fit(X, y)` → `predict(X)` | 5, 6, 8, 11, 12, 13, 16, 17 |
| Data badalna (scale / reduce / text→number) | `fit_transform(train)` → `transform(test / new)` | 3, 11, 13, 14, 17, 18, 19 |
| Clusters (labels bina y ke) | `fit_predict(X)` | 15 |
| Probability chahiye (ROC/AUC) | `predict_proba(X)` | 13 |

### Pattern 4 — Supervised ML ka 7-step skeleton (Lab 5, 6, 8, 11, 12, 13, 16)
```python
dataset = pd.read_csv("file.csv")                     # 1 Load      (ya: iris = load_iris())
X = dataset.iloc[:, [1, 2]].values                    # 2 X  → 2D   (ya: X = iris.data)
y = dataset.iloc[:, 5].values                         #   y  → 1D   (ya: y = iris.target)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)  # 3 Split
model = LogisticRegression()                          # 4 Model  ← SIRF YEH LINE har lab me badalti hai
model.fit(X_train, y_train)                           # 5 Train
y_pred = model.predict(X_test)                        # 6 Predict
cm = confusion_matrix(y_test, y_pred)                 # 7 Evaluate
OA = (cm[0, 0] + cm[1, 1]) / len(y_test) * 100
```
**Line 4 ki list:** Lab 5 `MLPClassifier` · 6 `LinearRegression` · 8 `LogisticRegression` · 11 `KNeighborsClassifier` · 12 `GaussianNB` · 13 `SVC` · 16 `DecisionTree / Bagging / RandomForest / AdaBoost / GradientBoosting`

### Pattern 5 — Data load ke sirf 2 tareeke
| Tareeka | Code | Labs |
|---|---|---|
| CSV file | `pd.read_csv()` → `dataset.iloc[rows, cols].values` | 1, 3, 5, 6, 8, 11, 15 |
| sklearn built-in | `load_iris()` / `load_digits()` / `load_breast_cancer()` → `.data`, `.target` | 7, 12, 13, 14, 16, 18, 19 |

**iloc yaad karne ki chart** (X me list/slice → 2D, y me single number → 1D):
| Lab | Dataset | X = `iloc[:, ?]` | y = `iloc[:, ?]` |
|---|---|---|---|
| 5 | IRIS.csv | `0:3` | `4` |
| 6 | salary_data.csv | `:-1` | `1` |
| 8 | Liss_III.csv | `[1, 2]` | `5` |
| 11 | Social_Network_Ads.csv | `[2, 3]` | `4` |
| 15 | Liss_III.csv | `[2, 3]` | `5` (sirf compare) |

### Pattern 6 — Scaling ka rule
```python
sc = StandardScaler()
X_train = sc.fit_transform(X_train)   # train se mean/std SEEKHO + badlo
X_test  = sc.transform(X_test)        # test pe wahi mean/std LAGAO (dobara fit nahi!)
```
Lab 11, 13 me aise. Lab 3, 14, 18, 19 me split nahi hai → poore `X` pe ek baar `fit_transform`.

### Pattern 7 — Metrics hamesha `(y_true, y_pred)` order me
- `confusion_matrix(y_test, y_pred)`, `accuracy_score(y_test, y_pred)`, `r2_score(y_test, y_pred)` …
- **OA formula** = diagonal ka sum / total × 100 → 2 class: `cm[0,0] + cm[1,1]` (Lab 8, 11, 15) · 3 class: `+ cm[2,2]` (Lab 5)
- 2×2 confusion matrix = `[[TN, FP], [FN, TP]]` → `tn, fp, fn, tp = cm.ravel()`

### Pattern 8 — Har graph = `plt.<type>(data)` + `plt.show()`
| Type | Function | Labs |
|---|---|---|
| Line | `plt.plot(x, y)` | 1, 2, 6, 13, 18, 20 |
| Points | `plt.scatter(x, y)` | 1, 6, 8, 11, 14, 15, 19 |
| Bars | `plt.bar(names, values)` | 1, 2, 16, 18 |
| Distribution | `plt.hist(data, bins=5)` / `plt.boxplot(data)` | 1, 2 |
| Share | `plt.pie(values, labels=..., autopct="%1.1f%%")` | 1, 2 |
| Regions | `plt.contourf(X1, X2, Z)` | 8, 11 |

**Class-wise colour ke 2 tareeke:** (a) ek line: `plt.scatter(x, y, c=labels, cmap='rainbow')` → Lab 1, 15, 19 · (b) loop: `for i in classes: plt.scatter(X[y == i, 0], X[y == i, 1])` → Lab 8, 11, 14

### Pattern 9 — Decision boundary template (Lab 8 = Lab 11, word-to-word same)
```python
X_set, y_set = X_train, y_train                                   # (test ke liye: X_test, y_test)
X1, X2 = np.meshgrid(np.arange(X_set[:, 0].min() - 1, X_set[:, 0].max() + 1, 0.01),
                     np.arange(X_set[:, 1].min() - 1, X_set[:, 1].max() + 1, 0.01))   # grid
Z = classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape)       # har grid point ki class
plt.contourf(X1, X2, Z, alpha=0.75, cmap=ListedColormap(('red', 'green')))            # regions
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1], c=ListedColormap(('red', 'green'))(i), label=j)
plt.show()
```
Yaad karne ki line: **"grid banao → flat karo → predict → wapas grid → colour bharo → asli points daalo"**

### Pattern 10 — NumPy stats family (sab `np.xxx(array)`)
`np.mean` · `np.median` · `np.std` · `np.var` · `np.percentile(a, 25)` · `np.min` · `np.max` · `np.sum`
→ `ddof=1` lagao toh **sample** (n − 1) version. Pandas `df.describe()` / `df.std()` default me **sample** std deta hai, NumPy `np.std()` default me **population**.

---

## B. 🏆 Top 25 — sabse zyada use hone wale (pehle inhe pakka karo)

| Rank | Function | Library | Freq | Labs | Useful |
|---:|---|---|:---:|---|---|
| 1 | `plt.show()` | Matplotlib | **12** | 1, 2, 6, 8, 11, 13, 14, 15, 16, 18, 19, 20 | ⭐⭐⭐⭐⭐ |
| 2 | `.fit(X, y)` | scikit-learn | **9** | 5, 6, 8, 11, 12, 13, 16, 17, 18 | ⭐⭐⭐⭐⭐ |
| 3 | `train_test_split()` | scikit-learn | **8** | 3, 5, 6, 8, 11, 12, 13, 16 | ⭐⭐⭐⭐⭐ |
| 4 | `.predict(X)` | scikit-learn | **8** | 5, 6, 8, 11, 12, 13, 16, 17 | ⭐⭐⭐⭐⭐ |
| 5 | `pd.read_csv()` | Pandas | **7** | 1, 3, 5, 6, 8, 11, 15 | ⭐⭐⭐⭐⭐ |
| 6 | `plt.scatter()` | Matplotlib | **7** | 1, 6, 8, 11, 14, 15, 19 | ⭐⭐⭐⭐⭐ |
| 7 | `.fit_transform(X)` | scikit-learn | **7** | 3, 11, 13, 14, 17, 18, 19 | ⭐⭐⭐⭐⭐ |
| 8 | `.data / .target / .feature_names / .target_names` | scikit-learn | **7** | 7, 12, 13, 14, 16, 18, 19 | ⭐⭐⭐⭐ |
| 9 | `plt.plot()` | Matplotlib | **6** | 1, 2, 6, 13, 18, 20 | ⭐⭐⭐⭐⭐ |
| 10 | `StandardScaler()` | scikit-learn | **6** | 3, 11, 13, 14, 18, 19 | ⭐⭐⭐⭐⭐ |
| 11 | `df.iloc[ ]` | Pandas | **5** | 5, 6, 8, 11, 15 | ⭐⭐⭐⭐⭐ |
| 12 | `.values` | Pandas | **5** | 5, 6, 8, 11, 15 | ⭐⭐⭐⭐⭐ |
| 13 | `confusion_matrix()` | scikit-learn | **5** | 5, 8, 11, 12, 15 | ⭐⭐⭐⭐⭐ |
| 14 | `np.min() / np.max()` | NumPy | **5** | 1, 7, 8, 11, 20 | ⭐⭐⭐⭐ |
| 15 | `np.array()` | NumPy | **4** | 1, 2, 8, 11 | ⭐⭐⭐⭐⭐ |
| 16 | `np.mean()` | NumPy | **4** | 1, 2, 6, 20 | ⭐⭐⭐⭐⭐ |
| 17 | `accuracy_score()` | scikit-learn | **4** | 12, 13, 16, 17 | ⭐⭐⭐⭐⭐ |
| 18 | `.shape` | NumPy | **4** | 8, 11, 14, 18 | ⭐⭐⭐⭐ |
| 19 | `plt.bar()` | Matplotlib | **4** | 1, 2, 16, 18 | ⭐⭐⭐⭐ |
| 20 | `load_iris()` | scikit-learn | **4** | 7, 12, 13, 14 | ⭐⭐⭐⭐ |
| 21 | `df.describe()` | Pandas | **3** | 1, 2, 3 | ⭐⭐⭐⭐⭐ |
| 22 | `pd.DataFrame()` | Pandas | **3** | 1, 2, 17 | ⭐⭐⭐⭐ |
| 23 | `.transform(X)` | scikit-learn | **3** | 11, 13, 17 | ⭐⭐⭐⭐ |
| 24 | `PCA()` | scikit-learn | **3** | 14, 18, 19 | ⭐⭐⭐⭐ |
| 25 | `.T` | NumPy | **3** | 1, 8, 11 | ⭐⭐⭐ |

---

## C. 🧬 Lab family table — kaunsa lab kis skeleton pe

| Lab | Topic | Data | Load | Prepare | Model / Core | Evaluate | Graph |
|---|---|---|---|---|---|---|---|
| 1 | NumPy/Pandas/Matplotlib basics | arrays, IRIS.csv | `read_csv` | `fillna` | — | `describe` | plot, bar, hist, pie, scatter |
| 2 | Basic statistics | marks list | list | — | — | mean … z-score, `describe` | hist, box, bar, pie, line |
| 3 | Preprocess + feature selection | iris.csv | `read_csv` | dup, missing, scale, split | — | `var`, `corr` | — |
| 5 | ANN (backprop) | IRIS.csv | `read_csv` + `iloc` | split | `MLPClassifier` | cm + OA | — |
| 6 | Linear regression | salary_data.csv | `read_csv` + `iloc` | split | `LinearRegression` | MSE, MAE, MAPE, R² | scatter + line |
| 7 | Distance measures | Iris | `load_iris` | — | NumPy formulas | 6 distances | — |
| 8 | Logistic regression | Liss_III.csv | `read_csv` + `iloc` | split | `LogisticRegression` | cm + OA | decision boundary |
| 11 | kNN | Social_Network_Ads.csv | `read_csv` + `iloc` | split + scale | `KNeighborsClassifier` | correct/wrong, cm, OA | decision boundary |
| 12 | Naive Bayes | Iris | `load_iris` | split | `GaussianNB` | acc, precision, recall, report | — |
| 13 | SVM + ROC | Iris | `load_iris` | split + scale + binarize | `SVC` | accuracy, AUC | ROC curves |
| 14 | PCA | Iris | `load_iris` | scale | `PCA(2)` | variance ratio | 2D scatter |
| 15 | K-Means | Liss_III.csv | `read_csv` + `iloc` | — | `KMeans` | cm + OA, inertia | clusters |
| 16 | Ensemble | breast cancer | `load_breast_cancer` | split | DT, Bagging, RF, AdaBoost, GB | accuracy | bar |
| 17 | Text sentiment | 8 reviews | `DataFrame` | clean + TF-IDF | `LogisticRegression` | accuracy, new predictions | — |
| 18 | PCA (large data) | digits | `load_digits` | scale | `PCA()` → `PCA(k)` | cumsum, k for 95 % | bar + line |
| 19 | UMAP | digits | `load_digits` | scale | `UMAP` + `PCA` | visual compare | 2 subplots |
| 20 | Q-Learning | 4×4 grid (code) | — | Q-table zeros | Q-learning loop | success % | reward curve |

### Lab × Library matrix

| Lab | np | pd | plt | sklearn | umap | std-lib | Essential functions |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [Lab 1](Lab-01_NumPy-Pandas-Matplotlib-Basics.md) | ✅ | ✅ | ✅ |  |  |  | 21 |
| [Lab 2](Lab-02_Basic-Statistics.md) | ✅ | ✅ | ✅ |  |  | ✅ | 15 |
| [Lab 3](Lab-03_Data-Preprocessing-Feature-Selection.md) | ✅ | ✅ |  | ✅ |  |  | 23 |
| [Lab 5](Lab-05_ANN-Backpropagation.md) |  | ✅ |  | ✅ |  |  | 8 |
| [Lab 6](Lab-06_Simple-Linear-Regression.md) | ✅ | ✅ | ✅ | ✅ |  |  | 14 |
| [Lab 7](Lab-07_Distance-Measures.md) | ✅ |  |  | ✅ |  |  | 8 |
| [Lab 8](Lab-08_Logistic-Regression.md) | ✅ | ✅ | ✅ | ✅ |  |  | 21 |
| [Lab 11](Lab-11_kNN-Classification.md) | ✅ | ✅ | ✅ | ✅ |  |  | 25 |
| [Lab 12](Lab-12_Naive-Bayes.md) |  |  |  | ✅ |  |  | 10 |
| [Lab 13](Lab-13_SVM-ROC-AUC.md) |  |  | ✅ | ✅ |  |  | 17 |
| [Lab 14](Lab-14_PCA-Feature-Reduction.md) | ✅ |  | ✅ | ✅ |  |  | 9 |
| [Lab 15](Lab-15_K-Means-Clustering.md) |  | ✅ | ✅ | ✅ |  |  | 10 |
| [Lab 16](Lab-16_Ensemble-Bagging-Boosting.md) |  |  | ✅ | ✅ |  |  | 11 |
| [Lab 17](Lab-17_Text-Preprocessing-Sentiment.md) |  | ✅ |  | ✅ |  | ✅ | 10 |
| [Lab 18](Lab-18_PCA-Large-Dataset.md) | ✅ |  | ✅ | ✅ |  |  | 13 |
| [Lab 19](Lab-19_UMAP-Dimensionality-Reduction.md) |  |  | ✅ | ✅ | ✅ |  | 9 |
| [Lab 20](Lab-20_Reinforcement-Learning-Q-Learning.md) | ✅ |  | ✅ |  |  |  | 8 |

---

## D. 📚 Full table — library-wise (100 functions / attributes)

> NumPy ka function NumPy me, Pandas ka Pandas me — kuch bhi mix nahi. Jahan same naam dono me hai (jaise `mean`, `std`, `var`, `shape`), dono library me **alag-alag row** hai, kyunki use alag hai.


### NumPy


**▸ Array banana / shape**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 1 | `np.array()` | Python list → NumPy array (fast maths) | 1, 2, 8, 11 | **L1:** 1D / 2D / 3D arrays banana, maths-stats-matrix exercises<br>**L2:** marks list → array, taaki `(arr - mean) / std` se z-score nikle<br>**L8, L11:** `np.array([X1.ravel(), X2.ravel()]).T` → grid ke saare (x, y) points | **4** | ⭐⭐⭐⭐⭐ |
| 2 | `.shape` | Array ka size → (rows, columns) | 8, 11, 14, 18 | **L8, L11:** `.reshape(X1.shape)` → predictions ko grid ke size me laana<br>**L14:** (150, 4) → (150, 2): reduction ka proof<br>**L18:** (1797, 64) → (1797, 40): kitne features bache | **4** | ⭐⭐⭐⭐ |
| 3 | `.T` | Transpose — rows ↔ columns | 1, 8, 11 | **L1:** `A.T` matrix ka transpose<br>**L8, L11:** (2, N) ko (N, 2) banana — har row ek grid point | **3** | ⭐⭐⭐ |
| 4 | `.ravel()` | Multi-D array → 1D (flat) | 8, 11 | **L8:** grid X1, X2 ko flat karke points banana<br>**L11:** grid flat karna + `cm.ravel()` → tn, fp, fn, tp nikalna | **2** | ⭐⭐⭐ |
| 5 | `.reshape()` | Array ka shape badalna (data same) | 8, 11 | **L8, L11:** 1D predictions → wapas grid shape (contourf ke liye) | **2** | ⭐⭐⭐ |
| 6 | `np.zeros()` | Zeros se bhara array | 20 | **L20:** Q-table (16 states × 4 actions) sab 0 se shuru | **1** | ⭐⭐ |
| 7 | `np.nan` | Missing value (Not a Number) | 1 | **L1:** jaan-bujh kar missing value daalna → `fillna` practice | **1** | ⭐⭐ |
| 8 | `np.number` | Saare numeric dtypes ka group | 3 | **L3:** `select_dtypes(include=np.number)` → sirf numeric columns | **1** | ⭐⭐ |

**▸ Statistics**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 9 | `np.mean()` | Average — Σx / n  (method form: `arr.mean()`) | 1, 2, 6, 20 | **L1:** `data.mean()` — array ka average<br>**L2:** marks ka mean (71.6) + z-score formula me<br>**L6:** MAPE = APE (percentage errors) ka mean<br>**L20:** last 50 episodes ka average reward | **4** | ⭐⭐⭐⭐⭐ |
| 10 | `np.median()` | Beech wali value (50th percentile) | 1, 2 | **L1:** data ka median<br>**L2:** marks ka median (71.5) | **2** | ⭐⭐⭐⭐ |
| 11 | `np.std()` | Standard deviation — spread  (`ddof=1` → sample) | 1, 2 | **L1:** `data.std()` — array ka std<br>**L2:** population std; `ddof=1` → sample std; z-score me σ | **2** | ⭐⭐⭐⭐ |
| 12 | `np.var()` | Variance = std²  (`ddof=1` → sample, n−1) | 2 | **L2:** population variance (197.64) aur sample variance (219.6) | **1** | ⭐⭐⭐ |
| 13 | `np.percentile()` | q-th percentile value | 2 | **L2:** Q1 (25), Q2 (50), Q3 (75) → IQR = Q3 − Q1 | **1** | ⭐⭐⭐ |
| 14 | `np.min() / np.max()` | Sabse chhoti / badi value  (method: `arr.min()`, `arr.max()`) | 1, 7, 8, 11, 20 | **L1:** data ka min aur max<br>**L7:** Chebyshev distance = `np.max(np.abs(p - q))`<br>**L8, L11:** `X_set[:, 0].min() - 1` … `.max() + 1` → grid ki range<br>**L20:** `np.max(Q[next_state])` → agle state ka best future value | **5** | ⭐⭐⭐⭐ |
| 15 | `np.sum()` | Total (Σ)  (method: `arr.sum()` — True ko 1 ginta hai) | 7, 11 | **L7:** distance formulas me Σ<br>**L11:** `(y_pred == y_test).sum()` → correct predictions ginna | **2** | ⭐⭐⭐⭐ |
| 16 | `np.cumsum()` | Running total: a, a+b, a+b+c … | 18 | **L18:** cumulative variance (PC1, PC1+PC2, …) | **1** | ⭐⭐ |
| 17 | `np.argmax()` | Sabse badi value ka INDEX | 18, 20 | **L18:** `np.argmax(cum >= 0.95) + 1` → pehla k jahan 95% variance poora<br>**L20:** `np.argmax(Q[state])` → best action (exploit) | **2** | ⭐⭐⭐ |
| 18 | `np.unique()` | Unique (alag-alag) values, sorted | 8, 11 | **L8:** classes (1, 2) pe loop → har class ke points alag colour<br>**L11:** classes (0, 1) pe loop → har class ke points alag colour | **2** | ⭐⭐⭐ |

**▸ Maths / Distance**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 19 | `np.abs()` | Absolute value \|x\| | 6, 7 | **L6:** MAPE me \|(pred − actual) / actual\|<br>**L7:** Manhattan / Minkowski / Chebyshev me \|p − q\| | **2** | ⭐⭐⭐⭐ |
| 20 | `np.sqrt()` | Square root √ | 7 | **L7:** Euclidean = √Σ(p − q)² | **1** | ⭐⭐⭐ |
| 21 | `np.dot()` | Dot product / matrix multiplication | 1, 7 | **L1:** matrix multiply A·B<br>**L7:** cosine ke liye p·q | **2** | ⭐⭐⭐ |
| 22 | `np.linalg.norm()` | Vector ki length (magnitude) ‖p‖ | 7 | **L7:** cosine ke denominator me ‖p‖ · ‖q‖ | **1** | ⭐⭐ |

**▸ Grid (decision boundary)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 23 | `np.arange()` | start se stop tak, step ke gap pe values | 8, 11 | **L8, L11:** min−1 se max+1 tak 0.01 step → grid ki ek axis | **2** | ⭐⭐⭐ |
| 24 | `np.meshgrid()` | 2 axes se poora 2D grid (X1, X2) | 8, 11 | **L8, L11:** decision boundary ke liye har (x, y) combination | **2** | ⭐⭐⭐ |

**▸ Random (RL)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 25 | `np.random.rand()` | 0 se 1 ke beech random number | 20 | **L20:** `< epsilon` ho toh explore (random action) | **1** | ⭐⭐ |
| 26 | `np.random.choice()` | Diye gaye options me se random choose | 20 | **L20:** random action (0–3) chunna | **1** | ⭐⭐ |

### Pandas


**▸ Load / Create**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 27 | `pd.read_csv()` | CSV file → DataFrame (table) | 1, 3, 5, 6, 8, 11, 15 | **L1:** IRIS.csv (read CSV + mini project)<br>**L3:** iris.csv (Part A), IRIS.csv (Part B)<br>**L5:** IRIS.csv<br>**L6:** salary_data.csv<br>**L8, L15:** Liss_III.csv<br>**L11:** Social_Network_Ads.csv | **7** | ⭐⭐⭐⭐⭐ |
| 28 | `pd.DataFrame()` | dict / array se table banana | 1, 2, 17 | **L1:** dict `{"Name": [...], "Marks": [...]}` se table<br>**L2:** marks list → table, taaki `describe()` chale<br>**L17:** reviews + sentiment ka table (CSV na ho toh) | **3** | ⭐⭐⭐⭐ |
| 29 | `pd.Series()` | 1D labelled column | 1 | **L1:** Series banana ka demo | **1** | ⭐⭐ |

**▸ Explore**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 30 | `df.head()` | Pehli 5 rows | 1, 3 | **L1:** CSV sahi load hua? check<br>**L3:** first 5 observations + ek column ki pehli values | **2** | ⭐⭐⭐⭐ |
| 31 | `df.shape / df.columns` | (rows, cols) aur column names (attributes) | 3 | **L3:** dataset ka size, column list; split ke baad `X_train.shape` | **1** | ⭐⭐⭐ |
| 32 | `df.describe()` | count, mean, std, min, 25/50/75 %, max — ek saath | 1, 2, 3 | **L1:** marks + IRIS ki summary<br>**L2:** marks summary (saare stats cross-check)<br>**L3:** IRIS summary (Part A + Part B) | **3** | ⭐⭐⭐⭐⭐ |
| 33 | `df.select_dtypes()` | Type ke hisaab se columns chunna | 3 | **L3:** sirf numeric columns (`include=np.number`) | **1** | ⭐⭐ |
| 34 | `df.mean()` | Har column ka average (pandas) | 1, 3 | **L1:** `df["Marks"].mean()` → missing value bharne ke liye<br>**L3:** har column ka mean + missing fill | **2** | ⭐⭐⭐⭐ |
| 35 | `df.std()` | Har column ka std (sample, n−1) | 3 | **L3:** har feature ka standard deviation | **1** | ⭐⭐⭐ |
| 36 | `value_counts()` | Har value kitni baar (`normalize=True` → %) | 3 | **L3:** class balance: 50 / 50 / 49 + proportions | **1** | ⭐⭐⭐ |

**▸ Select (indexing)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 37 | `df.iloc[ ]` | Position (number) se rows/cols chunna | 5, 6, 8, 11, 15 | **L5:** `[:, 0:3]` features, `[:, 4]` class<br>**L6:** `[:, :-1]` = X (last chhod ke), `[:, 1]` = Y<br>**L8:** `[:, [1, 2]]` = Band1, Band2; `[:, 5]` = Target<br>**L11:** `[:, [2, 3]]` = Age, Salary; `[:, 4]` = Purchased<br>**L15:** `[:, [2, 3]]` = Band_2, Band_3; `[:, 5]` = Target | **5** | ⭐⭐⭐⭐⭐ |
| 38 | `.values` | DataFrame / Series → NumPy array | 5, 6, 8, 11, 15 | **L5, L6, L8, L11, L15:** iloc ka result → array (sklearn ke liye) | **5** | ⭐⭐⭐⭐⭐ |
| 39 | `df.drop(columns=)` | Column hatana | 3 | **L3:** 'class' hata ke sirf features ka variance | **1** | ⭐⭐⭐ |

**▸ Clean**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 40 | `df.isnull()` | Missing values (True/False) — `.sum()` se count | 3 | **L3:** har column me kitne missing | **1** | ⭐⭐⭐⭐ |
| 41 | `df.fillna()` | Missing values bharna | 1, 3 | **L1:** NaN ko mean se bharna<br>**L3:** numeric → mean se, species → mode se | **2** | ⭐⭐⭐⭐ |
| 42 | `.mode()[0]` | Sabse frequent value (pandas) | 3 | **L3:** categorical column (species) ka missing fill | **1** | ⭐⭐ |
| 43 | `df.duplicated()` | Duplicate rows (True/False) — `.sum()` se count | 3 | **L3:** duplicates ginna (1 mila) | **1** | ⭐⭐⭐ |
| 44 | `df.drop_duplicates()` | Duplicate rows hatana | 3 | **L3:** 150 → 149 rows | **1** | ⭐⭐⭐ |
| 45 | `.apply()` | Har value pe ek function chalana | 17 | **L17:** har review pe `clean_text` lagana | **1** | ⭐⭐⭐ |

**▸ Feature selection**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 46 | `df.var()` | Har column ka variance | 3 | **L3:** kam variance wala feature (f2) hatao | **1** | ⭐⭐ |
| 47 | `df.corr()` | Correlation matrix (−1 se +1) | 3 | **L3:** aapas me highly correlated features (f3–f4) pakadna | **1** | ⭐⭐⭐ |
| 48 | `sort_values()` | Values ko order me lagana | 3 | **L3:** variance / correlation bade se chhote (`ascending=False`) | **1** | ⭐⭐ |
| 49 | `.abs() / .unstack()` | Negative hatao / matrix → pairs ki list | 3 | **L3:** corr matrix → (feature1, feature2) pairs, phir 0.9 se upar filter | **1** | ⭐ |

### Matplotlib


**▸ Graph types**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 50 | `plt.plot()` | Line graph (points ko line se jodo) | 1, 2, 6, 13, 18, 20 | **L1:** line plot<br>**L2:** line graph (temperature)<br>**L6:** regression line (blue)<br>**L13:** har class ka ROC curve + diagonal random line<br>**L18:** cumulative variance curve<br>**L20:** episode vs reward (learning curve) | **6** | ⭐⭐⭐⭐⭐ |
| 51 | `plt.scatter()` | Points (dots) plot  (`c=labels, cmap=` → class-wise colour) | 1, 6, 8, 11, 14, 15, 19 | **L1:** scatter + IRIS mini project (`c=class, cmap='rainbow'`)<br>**L6:** actual data points (red)<br>**L8, L11:** har class ke actual points boundary ke upar<br>**L14:** PC1 vs PC2, class-wise<br>**L15:** clusters (red / blue) + centroids (bade purple)<br>**L19:** UMAP 2D aur PCA 2D points (`c=y`) | **7** | ⭐⭐⭐⭐⭐ |
| 52 | `plt.bar()` | Bar chart | 1, 2, 16, 18 | **L1:** bar chart<br>**L2:** subjects ke marks<br>**L16:** har model ki accuracy compare<br>**L18:** har PC ka individual variance (scree) | **4** | ⭐⭐⭐⭐ |
| 53 | `plt.hist()` | Histogram — frequency distribution (`bins=`) | 1, 2 | **L1, L2:** marks distribution, `bins=5` | **2** | ⭐⭐⭐ |
| 54 | `plt.pie()` | Pie chart (`autopct` → % dikhata hai) | 1, 2 | **L1, L2:** subjects ka share | **2** | ⭐⭐⭐ |
| 55 | `plt.boxplot()` | Box plot — Q1, median, Q3, outliers | 2 | **L2:** marks ka spread ek nazar me | **1** | ⭐⭐ |
| 56 | `plt.contourf()` | Filled regions (2D grid ko colour se bharna) | 8, 11 | **L8, L11:** decision boundary: grid ko predicted class ke colour se | **2** | ⭐⭐⭐ |

**▸ Layout / Show**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 57 | `plt.subplot()` | Ek figure me kai plots (rows, cols, index) | 19 | **L19:** `(1, 2, 1)` UMAP aur `(1, 2, 2)` PCA side-by-side | **1** | ⭐⭐ |
| 58 | `plt.show()` | Graph screen pe dikhao — iske bina plot nahi dikhega | 1, 2, 6, 8, 11, 13, 14, 15, 16, 18, 19, 20 | **L1, L2, L6, L8, L11, L13, L14, L15, L16, L18, L19, L20:** har plot ke end me | **12** | ⭐⭐⭐⭐⭐ |
| 59 | `ListedColormap()` | Apni colour list se colormap  (`matplotlib.colors`) | 8, 11 | **L8:** ('blue', 'darkorange') — 2 classes ke 2 colours<br>**L11:** ('red', 'green') — 2 classes ke 2 colours | **2** | ⭐⭐ |

### scikit-learn


**▸ sklearn.datasets**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 60 | `load_iris()` | Iris (150 × 4, 3 classes) — CSV ki zaroorat nahi | 7, 12, 13, 14 | **L7:** 2 points chunne ke liye data<br>**L12, L13:** classification data<br>**L14:** PCA ke liye 4-feature data | **4** | ⭐⭐⭐⭐ |
| 61 | `load_breast_cancer()` | Breast cancer (569 × 30, 2 classes) | 16 | **L16:** ensemble models compare karne ke liye | **1** | ⭐⭐ |
| 62 | `load_digits()` | Digits images (1797 × 64, 10 classes) — 'large dataset' | 18, 19 | **L18:** bada data PCA ke liye<br>**L19:** bada data UMAP ke liye | **2** | ⭐⭐ |
| 63 | `.data / .target / .feature_names / .target_names` | Loaded dataset ke andar: X, y, column names, class names | 7, 12, 13, 14, 16, 18, 19 | **L7:** `.data` = points, `.feature_names` print<br>**L12:** X, y + feature/class names print<br>**L13:** X, y; `.target_names` ROC labels ke liye<br>**L14:** X, y; names print + plot legend<br>**L16:** X, y<br>**L18:** `.data` = X<br>**L19:** X, y (y se colour) | **7** | ⭐⭐⭐⭐ |

**▸ sklearn.model_selection**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 64 | `train_test_split()` | Data ko train / test me baantna | 3, 5, 6, 8, 11, 12, 13, 16 | **L3:** 80:20, `random_state=42`, `stratify=Y`<br>**L5:** 75:25 (random_state nahi → har run alag)<br>**L6:** `test_size=1/3`, `random_state=0` → 20 / 10<br>**L8, L11:** 75:25, `random_state=0` → 300 / 100<br>**L12, L13:** 80:20, `random_state=42`, `stratify=y`<br>**L16:** 67:33, `random_state=42`, `stratify=y` | **8** | ⭐⭐⭐⭐⭐ |

**▸ sklearn.preprocessing**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 65 | `StandardScaler()` | z-score scaling → mean 0, std 1 | 3, 11, 13, 14, 18, 19 | **L3:** standardization demo<br>**L11:** Age vs Salary ek scale pe (boundary plot)<br>**L13:** SVM se pehle scaling<br>**L14, L18:** PCA se pehle scaling<br>**L19:** UMAP / PCA se pehle scaling | **6** | ⭐⭐⭐⭐⭐ |
| 66 | `MinMaxScaler()` | Normalization → 0 se 1 | 3 | **L3:** normalization demo | **1** | ⭐⭐⭐ |
| 67 | `label_binarize()` | Labels → one-hot (har class ka 0/1 column) | 13 | **L13:** y (0, 1, 2) → 3 columns, ROC/AUC (One-vs-Rest) ke liye | **1** | ⭐⭐ |

**▸ Common methods (har sklearn object pe)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 68 | `.fit(X, y)` | Seekhna / train karna | 5, 6, 8, 11, 12, 13, 16, 17, 18 | **L5:** ANN train<br>**L6:** best-fit line seekhna<br>**L8:** logistic model train<br>**L11:** kNN train (2 baar: unscaled + scaled)<br>**L12:** Naive Bayes train<br>**L13:** SVM train<br>**L16:** loop me har model train<br>**L17:** TF-IDF features pe sentiment model<br>**L18:** `PCA()` fit → saare PCs ka variance | **9** | ⭐⭐⭐⭐⭐ |
| 69 | `.predict(X)` | Naye data ka output / class | 5, 6, 8, 11, 12, 13, 16, 17 | **L5:** test flowers ki class<br>**L6:** test salary + line ke liye train pe bhi<br>**L8, L11:** test class + grid ki class (boundary)<br>**L12, L13:** test class<br>**L16:** har model ka test prediction<br>**L17:** training reviews + new reviews ka sentiment | **8** | ⭐⭐⭐⭐⭐ |
| 70 | `.fit_transform(X)` | Seekho + data badlo (ek saath) | 3, 11, 13, 14, 17, 18, 19 | **L3:** StandardScaler & MinMaxScaler<br>**L11, L13:** X_train scale<br>**L14:** scale + PCA(2)<br>**L17:** text → TF-IDF matrix<br>**L18:** scale + PCA(k)<br>**L19:** scale + UMAP + PCA | **7** | ⭐⭐⭐⭐⭐ |
| 71 | `.transform(X)` | Pehle seekhe rule se sirf badlo (test / new data) | 11, 13, 17 | **L11, L13:** X_test ko train ke mean/std se scale<br>**L17:** new reviews → same vocabulary ka TF-IDF | **3** | ⭐⭐⭐⭐ |
| 72 | `.fit_predict(X)` | Seekho + har point ka label (clustering) | 15 | **L15:** har pixel ka cluster number (0, 1, …) | **1** | ⭐⭐⭐ |
| 73 | `.predict_proba(X)` | Har class ki probability | 13 | **L13:** ROC / AUC ke liye scores | **1** | ⭐⭐ |

**▸ Learned attributes (`_` pe khatam — fit ke BAAD milte hain)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 74 | `explained_variance_ratio_` | Har PC ne kitna % variance pakda | 14, 18 | **L14:** PC1 = 72.96 %, PC2 = 22.85 %<br>**L18:** har PC ka % → cumsum | **2** | ⭐⭐⭐ |
| 75 | `cluster_centers_` | K-Means ke centroids | 15 | **L15:** centroids plot karna | **1** | ⭐⭐ |
| 76 | `inertia_` | WCSS — points ka apne centroid se distance² ka total | 15 | **L15:** K badhao → inertia ghatega; elbow se best K | **1** | ⭐⭐ |

**▸ Models (supervised)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 77 | `MLPClassifier()` | Neural network (backpropagation)  — `sklearn.neural_network` | 5 | **L5:** `hidden_layer_sizes=(10, 10, 10)`, `max_iter=1000` | **1** | ⭐⭐⭐ |
| 78 | `LinearRegression()` | Seedhi line Y = b0 + b1·X  — `sklearn.linear_model` | 6 | **L6:** experience → salary | **1** | ⭐⭐⭐⭐ |
| 79 | `LogisticRegression()` | Sigmoid se class probability  — `sklearn.linear_model` | 8, 17 | **L8:** `random_state=0`, bands → class 1/2<br>**L17:** TF-IDF → Positive / Negative | **2** | ⭐⭐⭐⭐ |
| 80 | `KNeighborsClassifier()` | k nearest points ka majority vote  — `sklearn.neighbors` | 11 | **L11:** `n_neighbors=11, metric='minkowski', p=2` (p=2 = Euclidean) | **1** | ⭐⭐⭐ |
| 81 | `GaussianNB()` | Bayes theorem + normal distribution  — `sklearn.naive_bayes` | 12 | **L12:** Iris classify | **1** | ⭐⭐⭐ |
| 82 | `SVC()` | Support Vector Machine  — `sklearn.svm` | 13 | **L13:** `kernel='rbf', probability=True` (predict_proba ke liye zaroori) | **1** | ⭐⭐⭐ |
| 83 | `DecisionTreeClassifier()` | Ek decision tree  — `sklearn.tree` | 16 | **L16:** baseline single model + Bagging ka base estimator | **1** | ⭐⭐⭐ |
| 84 | `BaggingClassifier() / RandomForestClassifier()` | BAGGING family — parallel trees + voting  — `sklearn.ensemble` | 16 | **L16:** `n_estimators=20` — variance kam | **1** | ⭐⭐ |
| 85 | `AdaBoostClassifier() / GradientBoostingClassifier()` | BOOSTING family — sequential, galti sudhaarte hain  — `sklearn.ensemble` | 16 | **L16:** `n_estimators=20` — bias kam | **1** | ⭐⭐ |

**▸ Models (unsupervised / transformers)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 86 | `KMeans()` | K clusters banana  — `sklearn.cluster` | 15 | **L15:** `n_clusters=2, init='k-means++'` + K = 2…5 loop | **1** | ⭐⭐⭐ |
| 87 | `PCA()` | Principal Component Analysis  — `sklearn.decomposition` | 14, 18, 19 | **L14:** `n_components=2` (4 → 2)<br>**L18:** `PCA()` full + `PCA(n_components=k)`<br>**L19:** `n_components=2` — UMAP se compare | **3** | ⭐⭐⭐⭐ |
| 88 | `TfidfVectorizer()` | Text → TF-IDF numbers  — `sklearn.feature_extraction.text` | 17 | **L17:** cleaned reviews → numeric matrix | **1** | ⭐⭐ |

**▸ sklearn.metrics**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 89 | `confusion_matrix()` | Actual vs predicted ki table  [[TN, FP], [FN, TP]] | 5, 8, 11, 12, 15 | **L5:** 3×3 (3 classes) → OA<br>**L8:** 2×2 → OA<br>**L11:** 2×2 → TN, FP, FN, TP + OA<br>**L12:** 3×3 print<br>**L15:** clusters vs true classes (labels +1 karke) → OA | **5** | ⭐⭐⭐⭐⭐ |
| 90 | `accuracy_score()` | Sahi predictions / total | 12, 13, 16, 17 | **L12, L13:** accuracy (96.67 %)<br>**L16:** har model ki accuracy<br>**L17:** training accuracy | **4** | ⭐⭐⭐⭐⭐ |
| 91 | `precision_score() / recall_score()` | Precision = TP/(TP+FP), Recall = TP/(TP+FN) | 12 | **L12:** `average='macro'` (3 classes ka average), `zero_division=0` | **1** | ⭐⭐⭐ |
| 92 | `classification_report()` | Har class ka precision, recall, f1, support — ek table | 12 | **L12:** `target_names=iris.target_names` | **1** | ⭐⭐⭐ |
| 93 | `mean_squared_error() / mean_absolute_error()` | MSE = mean(err²), MAE = mean(\|err\|) | 6 | **L6:** MSE (→ RMSE = MSE ** 0.5) aur MAE | **1** | ⭐⭐⭐ |
| 94 | `r2_score()` | R² — fit kitna achha (1 = perfect) | 6 | **L6:** R² = 0.975 | **1** | ⭐⭐⭐ |
| 95 | `roc_curve()` | Thresholds pe (FPR, TPR) points | 13 | **L13:** har class ka ROC curve | **1** | ⭐⭐ |
| 96 | `auc()` | Curve ke neeche ka area | 13 | **L13:** har class ka AUC (legend me) | **1** | ⭐⭐ |
| 97 | `roc_auc_score()` | Seedha ek AUC number | 13 | **L13:** `average='macro', multi_class='ovr'` → 0.9967 | **1** | ⭐⭐ |

### UMAP (umap-learn)


**▸ umap**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 98 | `umap.UMAP()` | Non-linear dimensionality reduction | 19 | **L19:** `n_neighbors=15, min_dist=0.1, n_components=2` | **1** | ⭐⭐ |

### Python std-lib (import karna padta hai)


**▸ statistics / re**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 99 | `statistics.mode()` | Mode — sabse zyada baar aane wali value | 2 | **L2:** mode (NumPy me mode nahi hota) | **1** | ⭐⭐ |
| 100 | `re.sub()` | Regex pattern match karke replace | 17 | **L17:** `[^\w\s]` → punctuation hatao, `\d+` → numbers hatao | **1** | ⭐⭐⭐ |

---

## E. 🎨 Optional / cosmetic — bina inke bhi program chalega

Yeh **essential list me count nahi** kiye gaye. Exam me time ho toh lagao (graph sundar dikhta hai), warna skip.

| Lab | Optional (bina inke bhi program chalega) | Kyun optional |
|---|---|---|
| [Lab 1](Lab-01_NumPy-Pandas-Matplotlib-Basics.md) | `plt.title()` | sirf sajawat (cosmetic) |
| [Lab 2](Lab-02_Basic-Statistics.md) | `np.round()` | z-score ko sirf 2 decimal me dikhane ke liye |
| [Lab 2](Lab-02_Basic-Statistics.md) | `plt.figure(figsize=), plt.title(), plt.xlabel(), plt.ylabel(), plt.grid()` | sirf sajawat (cosmetic) |
| [Lab 3](Lab-03_Data-Preprocessing-Feature-Selection.md) | `pd.DataFrame(X_scaled, columns=...)` | scaled array ko sirf table jaisa print karne ke liye |
| [Lab 5](Lab-05_ANN-Backpropagation.md) | `import sklearn` | record me hai par faltu — kahin use nahi hota |
| [Lab 6](Lab-06_Simple-Linear-Regression.md) | `plt.title(), plt.xlabel(), plt.ylabel()` | sirf sajawat (cosmetic) |
| [Lab 7](Lab-07_Distance-Measures.md) | `X.shape` | dataset info print — distance ke liye zaroori nahi |
| [Lab 8](Lab-08_Logistic-Regression.md) | `plt.xlim(), plt.ylim(), plt.title(), plt.xlabel(), plt.ylabel(), plt.legend()` | sirf sajawat (cosmetic) |
| [Lab 8](Lab-08_Logistic-Regression.md) | `error = Y_pred - Y_test` | record me hai par kahin use nahi hota |
| [Lab 11](Lab-11_kNN-Classification.md) | `plt.xlim(), plt.ylim(), plt.title(), plt.xlabel(), plt.ylabel(), plt.legend()` | sirf sajawat (cosmetic) |
| [Lab 11](Lab-11_kNN-Classification.md) | `import sklearn as sk` | record me hai par faltu |
| [Lab 13](Lab-13_SVM-ROC-AUC.md) | `plt.figure(), plt.xlabel(), plt.ylabel(), plt.title(), plt.legend(), plt.grid(), plt.tight_layout()` | sirf sajawat (cosmetic) |
| [Lab 14](Lab-14_PCA-Feature-Reduction.md) | `plt.figure(), plt.xlabel(), plt.ylabel(), plt.title(), plt.legend(), plt.grid()` | sirf sajawat (cosmetic) |
| [Lab 14](Lab-14_PCA-Feature-Reduction.md) | `import numpy as np` | record me import hai par use nahi hota |
| [Lab 15](Lab-15_K-Means-Clustering.md) | `plt.title(), plt.xlabel(), plt.ylabel(), plt.legend()` | sirf sajawat (cosmetic) |
| [Lab 16](Lab-16_Ensemble-Bagging-Boosting.md) | `plt.ylabel(), plt.title()` | sirf sajawat (cosmetic) |
| [Lab 17](Lab-17_Text-Preprocessing-Sentiment.md) | `X.shape` | TF-IDF matrix ka size dekhne ke liye |
| [Lab 18](Lab-18_PCA-Large-Dataset.md) | `plt.axhline(), plt.xlabel(), plt.ylabel(), plt.title(), plt.legend()` | sirf sajawat (cosmetic) |
| [Lab 19](Lab-19_UMAP-Dimensionality-Reduction.md) | `X.shape / X_umap.shape print` | size dekhne ke liye |
| [Lab 19](Lab-19_UMAP-Dimensionality-Reduction.md) | `plt.figure(figsize=), plt.title()` | sirf sajawat (cosmetic) |
| [Lab 20](Lab-20_Reinforcement-Learning-Q-Learning.md) | `plt.xlabel(), plt.ylabel(), plt.title()` | sirf sajawat (cosmetic) |

**Sajawat kit (ek baar yaad karo, har graph pe chalta hai):** `plt.figure(figsize=(8, 6))` · `plt.title("...")` · `plt.xlabel("...")` · `plt.ylabel("...")` · `plt.legend()` · `plt.grid(True)` · `plt.tight_layout()` · `plt.xlim()` / `plt.ylim()`

---

## F. 📦 Import cheat-sheet (sklearn ka module naam yaad rakhna sabse mushkil — yahan sab ek jagah)

| Import line | Kis lab me |
|---|---|
| `from matplotlib.colors import ListedColormap` | 8, 11 |
| `from sklearn.datasets import load_iris` | 7, 12, 13, 14 |
| `from sklearn.datasets import load_breast_cancer` | 16 |
| `from sklearn.datasets import load_digits` | 18, 19 |
| `from sklearn.model_selection import train_test_split` | 3, 5, 6, 8, 11, 12, 13, 16 |
| `from sklearn.preprocessing import StandardScaler` | 3, 11, 13, 14, 18, 19 |
| `from sklearn.preprocessing import MinMaxScaler` | 3 |
| `from sklearn.preprocessing import label_binarize` | 13 |
| `from sklearn.neural_network import MLPClassifier` | 5 |
| `from sklearn.linear_model import LinearRegression` | 6 |
| `from sklearn.linear_model import LogisticRegression` | 8, 17 |
| `from sklearn.neighbors import KNeighborsClassifier` | 11 |
| `from sklearn.naive_bayes import GaussianNB` | 12 |
| `from sklearn.svm import SVC` | 13 |
| `from sklearn.tree import DecisionTreeClassifier` | 16 |
| `from sklearn.ensemble import BaggingClassifier, RandomForestClassifier` | 16 |
| `from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier` | 16 |
| `from sklearn.cluster import KMeans` | 15 |
| `from sklearn.decomposition import PCA` | 14, 18, 19 |
| `from sklearn.feature_extraction.text import TfidfVectorizer` | 17 |
| `from sklearn.metrics import confusion_matrix` | 5, 8, 11, 12, 15 |
| `from sklearn.metrics import accuracy_score` | 12, 13, 16, 17 |
| `from sklearn.metrics import precision_score, recall_score` | 12 |
| `from sklearn.metrics import classification_report` | 12 |
| `from sklearn.metrics import mean_squared_error, mean_absolute_error` | 6 |
| `from sklearn.metrics import r2_score` | 6 |
| `from sklearn.metrics import roc_curve` | 13 |
| `from sklearn.metrics import auc` | 13 |
| `from sklearn.metrics import roc_auc_score` | 13 |
| `import umap   # pip install umap-learn` | 19 |
| `from statistics import mode` | 2 |
| `import re` | 17 |

**Trick:** module = model ka "family naam" → `linear_model` (Linear/Logistic), `neighbors` (KNN), `naive_bayes`, `svm`, `tree`, `ensemble` (Bagging/RF/Ada/GB), `neural_network` (MLP), `cluster` (KMeans), `decomposition` (PCA), `preprocessing` (scalers), `model_selection` (split), `metrics` (saare scores), `datasets` (load_xxx).

[🏠 Index](README.md)
