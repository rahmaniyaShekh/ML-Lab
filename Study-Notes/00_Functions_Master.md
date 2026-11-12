# 📋 Functions Master Sheet — ML Lab (17 labs)

> **Labs covered:** 1, 2, 3, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20
> **Sirf library functions** (NumPy, Pandas, Matplotlib, scikit-learn, UMAP + `statistics`/`re`). Core Python (`print`, `len`, `range`, `max` …) nahi hain.
> **Sirf essential:** jo function hata do toh program ka koi result / graph nahi banega. Sajawat wale (`title`, `xlabel`, `legend` …) alag list me (**Section E**, neeche) hain.

[🏠 Index](README.md)

**Kaise padhein:**
1. **Section A (Patterns)** — pehle "soch" samjho. Yeh poore lab ka DNA hai.
2. **Section B (Top 25)** — sabse zyada use hone wale functions pakke karo.
3. **Section D (Full table)** — dictionary ki tarah. Har function ke saath **aasaan explanation + Syntax + chhota Example (input → output)** hai. Saare examples chala ke check kiye gaye hain.

| Column | Matlab |
|---|---|
| **Labs** | kin labs me use hua |
| **Freq** | 17 me se kitne labs me (jitna zyada, utna pehle yaad karo) |
| **Useful** | ⭐⭐⭐⭐⭐ = har jagah kaam aata hai / exam me pakka · ⭐ = sirf ek khaas lab ke liye |

---

## A. 🔑 Patterns — pehle "soch" samjho, phir code

> Har pattern me 3 hisse: **🧠 Samjho** (aasaan bhasha / real-life example) → **💻 Code** (har line pe comment) → **📍 Kahan aata hai** (labs).
> Yeh 12 patterns samajh liye toh kisi bhi lab ka 70–80 % code apne aap ban jaata hai.

### 🗺️ Big picture — har ML program ki kahani ek jaisi hai

🧠 **Socho tum ek student ko padha rahe ho:** pehle **kitaab laao** (data) → usme **sawaal aur jawab alag** karo (X, y) → kuch sawaal **exam ke liye chhupa do** (test split) → student ko **padhao** (fit) → **exam lo** (predict) → **number do** (accuracy) → **report card dikhao** (graph). Har ML lab yahi kahani hai — bas kitaab (dataset) aur student (model) badalte hain.

```mermaid
flowchart TD
    A["1. Data laao<br/>pd.read_csv() / load_iris() / pd.DataFrame()"]:::load --> B["2. X aur y alag karo<br/>X = sawaal (features), y = jawab (label)"]:::load
    B --> C["3. Taiyaari<br/>train_test_split(), StandardScaler(), fillna()"]:::prep
    C --> D["4. Model banao aur seekhao<br/>model = ModelName(), phir model.fit(X_train, y_train)"]:::model
    D --> F["5. Model se kaam lo<br/>predict() = answer, transform() = naya data"]:::model
    F --> G["6. Check karo<br/>confusion_matrix(), accuracy_score(), r2_score()"]:::eval
    G --> H["7. Dikhao<br/>plt.scatter() / plt.plot() ... plt.show()"]:::plot
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

- **Lab 1, 2, 3** → sirf step 1, 2, 3, 6, 7 (data handling seekhna, model nahi).
- **Lab 14, 15, 18, 19** → unsupervised: **y nahi chahiye** (sirf X), step 4–5 me `fit_transform` / `fit_predict`.
- **Lab 7** → model ki jagah khud ke NumPy formulas. **Lab 20** → data ki jagah ek environment (game).

---

### Pattern 1 — Import: library ko bulaana

🧠 `import numpy as np` = "numpy library lao aur use **np** naam (nickname) do" → ab har jagah `numpy.mean()` ki jagah sirf `np.mean()`.
`from A import B` = "A library me se **sirf B** lao" → phir seedha `B()` likh sakte ho, aage `A.` nahi lagana.

💻
```python
import numpy as np                 # poori NumPy, nickname "np"     → numbers / arrays / maths
import pandas as pd                # poori Pandas, nickname "pd"    → tables (CSV)
import matplotlib.pyplot as plt    # matplotlib ka "pyplot" hissa   → graphs
from sklearn.linear_model import LinearRegression   # sklearn ki linear_model family se sirf LinearRegression
```

**sklearn ka "address" yaad karne ki trick:** `from sklearn.<family> import <Cheez>` — family = us cheez ka **ghar**. Kaam socho → ghar mil jayega:

| Kaam kya hai? | Family (ghar) | Kya import hota hai | 📍 Labs |
|---|---|---|---|
| Ready-made data chahiye | `datasets` | `load_iris`, `load_digits`, `load_breast_cancer` | 7, 12, 13, 14, 16, 18, 19 |
| Train / test baantna | `model_selection` | `train_test_split` | 3, 5, 6, 8, 11, 12, 13, 16 |
| Scale / encode karna | `preprocessing` | `StandardScaler`, `MinMaxScaler`, `label_binarize` | 3, 11, 13, 14, 18, 19 |
| Seedhi line wale models | `linear_model` | `LinearRegression`, `LogisticRegression` | 6, 8, 17 |
| Paas wale padosi | `neighbors` | `KNeighborsClassifier` | 11 |
| Bayes theorem | `naive_bayes` | `GaussianNB` | 12 |
| Support vector | `svm` | `SVC` | 13 |
| Ek tree | `tree` | `DecisionTreeClassifier` | 16 |
| Bahut saare models ki team | `ensemble` | `BaggingClassifier`, `RandomForestClassifier`, `AdaBoostClassifier`, `GradientBoostingClassifier` | 16 |
| Neural network | `neural_network` | `MLPClassifier` | 5 |
| Groups banana | `cluster` | `KMeans` | 15 |
| Features kam karna | `decomposition` | `PCA` | 14, 18, 19 |
| Text → numbers | `feature_extraction.text` | `TfidfVectorizer` | 17 |
| Score / number dena | `metrics` | `confusion_matrix`, `accuracy_score`, `r2_score`, `roc_curve` … | 5, 6, 8, 11, 12, 13, 15, 16, 17 |

---

### Pattern 2 — Naam dekh ke pehchano: Class, function ya result?

🧠 sklearn me **3 tarah ke naam** hote hain, aur naam ka style hi bata deta hai ki kaise use karna hai:

| Naam ka style | Kya hai | Real-life example | Kaise use karo | Examples |
|---|---|---|---|---|
| **CamelCase** (har shabd Capital se) | **Class** | machine ka **design** | `()` lagao → asli machine (**object**) banti hai → variable me rakho → uske buttons dabao (`.fit()`, `.predict()`) | `StandardScaler`, `KMeans`, `PCA`, `SVC` |
| **snake_case** (chhote letters + `_`) | **Function** | **calculator ka button** | seedha call karo, turant answer — koi object nahi | `train_test_split`, `confusion_matrix`, `accuracy_score`, `load_iris` |
| **`_` pe khatam** | **Result (attribute)** | machine ne **seekhne ke baad** jo report likhi | `object.naam_` — `fit` ke **baad** hi milta hai, pehle maango toh error | `explained_variance_ratio_`, `cluster_centers_`, `inertia_` |

💻
```python
scaler = StandardScaler()              # CamelCase → Class + () → object (machine) bani, variable me rakhi
X_s = scaler.fit_transform(X)          # machine ka button dabaya → data scale ho gaya

cm = confusion_matrix(y_test, y_pred)  # snake_case → function → seedha answer mila, koi object nahi

pca = PCA(n_components=2)              # Class → object
pca.fit(X)                             # seekha
print(pca.explained_variance_ratio_)   # "_" wala result → fit ke BAAD hi milta hai
```

---

### Pattern 3 — `fit`, `predict`, `transform`: kaun kab?

🧠 Do real-life example se samjho:
- **Model = student.** `fit(X, y)` = **padhai** (sawaal + jawab dono dikhao). `predict(X)` = **exam** (sirf sawaal do, student khud jawab dega).
- **Scaler / PCA / TF-IDF = darzi (tailor).** `fit(X)` = **naap lena** (mean, std, directions, words). `transform(X)` = us naap se **kapda kaatna** (data badalna). `fit_transform(X)` = naap bhi lo aur usi kapde ko kaat bhi do — ek line me.
- **K-Means = group banane wala.** `fit_predict(X)` = groups banao **aur** batao kaun kis group me.

```mermaid
flowchart LR
    T["Training data<br/>X_train, y_train"]:::load -->|"fit()"| M["Seekha hua object<br/>model / scaler / PCA"]:::model
    N["Naya ya test data<br/>X_test"]:::load --> M
    M -->|"predict()"| P["Answer<br/>class ya number"]:::eval
    M -->|"transform()"| Q["Badla hua data<br/>scaled / reduced / numbers"]:::prep
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

| Object | `fit` me kya seekhta hai | Uske baad kya bulao | 📍 Labs |
|---|---|---|---|
| Model (`LinearRegression`, `SVC`, `KNeighborsClassifier` …) | line / boundary / rules | `predict(X_test)` → answer | 5, 6, 8, 11, 12, 13, 16, 17 |
| `StandardScaler` / `MinMaxScaler` | har column ka mean, std / min, max | `transform(X)` → scaled data | 3, 11, 13, 14, 18, 19 |
| `PCA` / `umap.UMAP` | nayi directions / layout | `fit_transform(X)` → kam columns | 14, 18, 19 |
| `TfidfVectorizer` | words ki list (vocabulary) | `transform(texts)` → numbers | 17 |
| `KMeans` | centroids | `fit_predict(X)` → group labels | 15 |
| `SVC(probability=True)` | boundary | `predict_proba(X)` → har class ka % | 13 |

---

### Pattern 4 — X aur y: sawaal aur jawab

🧠 **X = sawaal** (features / inputs) — ek table: har **row = ek sample** (ek flower, ek user, ek pixel), har **column = ek feature** (length, age, band…). Isliye X hamesha **2D** hota hai: shape `(rows, features)`.
**y = jawab** (label / target) — har row ka ek answer → sirf ek column → **1D**: shape `(rows,)`.
*Example IRIS:* X = (150, 4) → 150 flowers × 4 measurements · y = (150,) → har flower ki class.

💻 CSV se X, y nikalna — `iloc[ROWS, COLUMNS]`:
```python
X = dataset.iloc[:, [1, 2]].values   # ":" = saari rows, [1, 2] = column 1 aur 2  → 2D (X)
y = dataset.iloc[:, 5].values        # akela number 5 = sirf column 5            → 1D (y)
```

| `iloc` me likha | Matlab | Result |
|---|---|---|
| `:` | saari rows (ya saare columns) | — |
| `0:3` | column 0, 1, 2 (**3 shamil nahi**) | 2D |
| `[1, 2]` | sirf column 1 aur 2 | 2D |
| `:-1` | aakhri column chhod ke sab | 2D |
| `4` (akela number) | sirf column 4 | **1D** |
| `.values` (end me) | Pandas table → NumPy array | — |

📍 **Har lab ka iloc** (yaad karne layak):

| Lab | Dataset | X = `iloc[:, ?]` | y = `iloc[:, ?]` |
|---|---|---|---|
| 5 | IRIS.csv | `0:3` (f1, f2, f3) | `4` (class) |
| 6 | salary_data.csv | `:-1` (YearsExperience) | `1` (Salary) |
| 8 | Liss_III.csv | `[1, 2]` (B1, B2) | `5` (Target) |
| 11 | Social_Network_Ads.csv | `[2, 3]` (Age, Salary) | `4` (Purchased) |
| 15 | Liss_III.csv | `[2, 3]` (B2, B3) | `5` (sirf compare ke liye) |

---

### Pattern 5 — Data laane ke sirf 2 tareeke

🧠 Data ya toh **file (CSV)** me hota hai, ya **sklearn ke andar pehle se** rakha hota hai. Dono ka end result same: X aur y.

💻
```python
# Tareeka 1: CSV file  →  Lab 1, 3, 5, 6, 8, 11, 15
dataset = pd.read_csv("Liss_III.csv")      # file → table
X = dataset.iloc[:, [1, 2]].values         # position se columns chuno
y = dataset.iloc[:, 5].values

# Tareeka 2: sklearn built-in  →  Lab 7, 12, 13, 14, 16, 18, 19
iris = load_iris()                         # (load_digits / load_breast_cancer bhi same)
X = iris.data                              # .data   = X
y = iris.target                            # .target = y
```
Tisra (kam use): khud ki list / dict → `pd.DataFrame({...})` (Lab 1, 2, 17).

---

### Pattern 6 — Train / test split: exam ke sawaal chhupao

🧠 Agar exam ke sawaal padhai me hi dikha do toh student 100 % laayega, par asal me kuch nahi seekha. Isliye data ka ek hissa (**test**) **chhupa** ke rakhte hain — model sirf **train** se seekhta hai, phir test pe check hota hai. Tabhi accuracy sach hoti hai.

💻
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,     # 25 % test, 75 % train
    random_state=0,     # har run me same baantwara → same result
    stratify=y)         # (optional) train aur test dono me classes ka ratio same
```
**Order yaad:** "X pehle, y baad — aur har ek me train pehle, test baad" → `X_train, X_test, y_train, y_test`.

📍
| Lab | test_size | random_state | stratify |
|---|---|---|---|
| 3 | 0.20 | 42 | ✅ |
| 5 | 0.25 | — (har run alag) | — |
| 6 | 1/3 | 0 | — |
| 8, 11 | 0.25 | 0 | — |
| 12, 13 | 0.2 | 42 | ✅ |
| 16 | 0.33 | 42 | ✅ |

---

### Pattern 7 — Supervised ML ka 7-line skeleton (Lab 5, 6, 8, 11, 12, 13, 16)

🧠 Upar ke patterns 4 + 6 + 3 + 9 ko jodo toh poora program ban jaata hai. **Har supervised lab me sirf line 4 (model) badalti hai**, baaki structure same.

💻
```python
dataset = pd.read_csv("file.csv")                     # 1. Load          (ya: iris = load_iris())
X = dataset.iloc[:, [1, 2]].values                    # 2. X (2D)        (ya: X = iris.data)
y = dataset.iloc[:, 5].values                         #    y (1D)        (ya: y = iris.target)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)  # 3. Split
model = LogisticRegression()                          # 4. Model  ← SIRF YEH LINE badalti hai
model.fit(X_train, y_train)                           # 5. Padhai (train)
y_pred = model.predict(X_test)                        # 6. Exam (predict)
cm = confusion_matrix(y_test, y_pred)                 # 7. Check (evaluate)
OA = (cm[0, 0] + cm[1, 1]) / len(y_test) * 100
```

📍 **Line 4 ki list:** Lab 5 `MLPClassifier(hidden_layer_sizes=(10, 10, 10), max_iter=1000)` · 6 `LinearRegression()` · 8 `LogisticRegression(random_state=0)` · 11 `KNeighborsClassifier(n_neighbors=11, metric='minkowski', p=2)` · 12 `GaussianNB()` · 13 `SVC(kernel='rbf', probability=True)` · 16 `DecisionTree / Bagging / RandomForest / AdaBoost / GradientBoosting`

---

### Pattern 8 — Scaling: pehle naap lo, phir kaato

🧠 **Kyun?** Age 20–60 aur Salary 15,000–1,50,000. Do logon ki "doori" nikaloge toh salary ka farak hi sab kuch tay karega, age ka koi matlab nahi rahega. **StandardScaler** dono columns ko ek hi scale (mean 0, std 1) pe le aata hai.
**Rule:** naap (mean, std) **sirf train se** lo → test pe **wahi naap** lagao. Test = future ka data; future ka mean pehle se pata nahi hota.

💻
```python
sc = StandardScaler()
X_train = sc.fit_transform(X_train)   # train se mean/std SEEKHO + train ko badlo
X_test  = sc.transform(X_test)        # test pe WAHI mean/std lagao (dobara fit NAHI)
```

📍 Kab zaroori: **distance / margin** wale models — kNN (Lab 11), SVM (Lab 13); aur **PCA / UMAP** (Lab 14, 18, 19 — inme split nahi, toh poore X pe ek baar `fit_transform`). Lab 3 me sirf demo.

---

### Pattern 9 — Result check karna (Evaluate)

🧠 **Classification ke liye confusion matrix** = "kitne sahi, kitne galat, aur kis taraf galat":

```
                    Predicted: 0      Predicted: 1
Actual: 0   →          TN                FP         TN = 0 tha, 0 bola ✔    FP = 0 tha, 1 bola ✘
Actual: 1   →          FN                TP         FN = 1 tha, 0 bola ✘    TP = 1 tha, 1 bola ✔
```
- **Diagonal (TN, TP) = sahi** predictions. Baaki = galtiyan.
- **OA (Overall Accuracy)** = diagonal ka jod ÷ total × 100.
- *Example Lab 8:* `[[52, 2], [3, 43]]` → (52 + 43) ÷ 100 × 100 = **95 %**.

💻
```python
cm = confusion_matrix(y_test, y_pred)                    # hamesha (actual, predicted) order
OA = (cm[0, 0] + cm[1, 1]) / len(y_test) * 100           # 2 class  (Lab 8, 11, 15)
OA = (cm[0, 0] + cm[1, 1] + cm[2, 2]) / len(y_test) * 100   # 3 class  (Lab 5)
tn, fp, fn, tp = cm.ravel()                              # 2×2 ke 4 numbers alag (Lab 11)
acc = accuracy_score(y_test, y_pred)                     # same cheez, 0–1 me (Lab 12, 13, 16, 17)
```

🧠 **Regression ke liye (Lab 6)** — answer number hai, toh "kitna door" naapte hain:

| Metric | Matlab | Achha kab |
|---|---|---|
| MAE | average galti | kam |
| MSE | galti² ka average (badi galti = zyada saza) | kam |
| RMSE | √MSE (wapas rupees / original unit me) | kam |
| MAPE | average % galti | kam |
| R² | model ne kitna samjha (1 = perfect) | 1 ke paas |

**Rule:** saare metric functions me order **`(y_true, y_pred)`** — pehle asli, phir predicted.

---

### Pattern 10 — Graph banana

🧠 Har graph **3 kadam**: **banao** (`plt.<type>(...)`) → *(optional)* **sajao** (`title`, `xlabel`, `legend`) → **dikhao** (`plt.show()`).

| Kya dikhana hai | Function | 📍 Labs |
|---|---|---|
| Trend / curve (time ke saath, line) | `plt.plot(x, y)` | 1, 2, 6, 13, 18, 20 |
| Har sample ek dot (2 features) | `plt.scatter(x, y)` | 1, 6, 8, 11, 14, 15, 19 |
| Categories compare | `plt.bar(names, values)` | 1, 2, 16, 18 |
| Data kaise faila hai | `plt.hist(data, bins=5)` / `plt.boxplot(data)` | 1, 2 |
| Poore me kiska kitna hissa | `plt.pie(values, labels=..., autopct="%1.1f%%")` | 1, 2 |
| 2D area ko rangna (boundary) | `plt.contourf(X1, X2, Z)` | 8, 11 |
| Do graph side-by-side | `plt.subplot(1, 2, 1)` … `plt.subplot(1, 2, 2)` | 19 |

💻 **Har class ko alag colour dene ke 2 tareeke:**
```python
# (a) Ek line — labels ko c= me do, cmap colours chunega      → Lab 1, 15, 19
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="rainbow")

# (b) Loop — har class ke points alag-alag scatter (legend ke liye achha)   → Lab 8, 11, 14
for i in np.unique(y):
    plt.scatter(X[y == i, 0], X[y == i, 1], label=i)   # y == i → sirf class i ki rows
plt.show()
```

---

### Pattern 11 — Decision boundary (Lab 8 = Lab 11, word-to-word same)

🧠 **Idea:** graph ke poore area ko **bahut chhote dots** (0.01 ke gap pe) se bhar do → har dot ke liye model se pucho "yeh kis class ka hai?" → dot ko us class ke colour se rang do → do rangeen regions ban jaate hain, unke beech ki line = **decision boundary**. Upar se asli data points daal do taaki dikhe model kitna sahi hai.

💻
```python
X_set, y_set = X_train, y_train                                        # (test ke liye: X_test, y_test)
# 1. Grid: x-axis aur y-axis pe min-1 se max+1 tak, 0.01 ke gap pe
X1, X2 = np.meshgrid(np.arange(X_set[:, 0].min() - 1, X_set[:, 0].max() + 1, 0.01),
                     np.arange(X_set[:, 1].min() - 1, X_set[:, 1].max() + 1, 0.01))
# 2. Flat karo → (N, 2) points → 3. predict → 4. wapas grid shape
Z = classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape)
# 5. Regions ko class ke colour se bharo
plt.contourf(X1, X2, Z, alpha=0.75, cmap=ListedColormap(('red', 'green')))
# 6. Asli points upar daalo (har class alag colour)
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1], c=ListedColormap(('red', 'green'))(i), label=j)
plt.show()
```
**Mantra:** "grid banao → flat karo → predict → wapas grid → colour bharo → asli points daalo".
(Record me `contourf` ke andar seedha `classifier.predict(...).reshape(X1.shape)` likha hai — yahan samajhne ke liye `Z` me alag rakha.)

---

### Pattern 12 — Same naam, alag library (confuse mat hona)

🧠 Kuch kaam NumPy aur Pandas dono me hain, par **default thoda alag** — viva me poochte hain:

| Kaam | NumPy | Pandas | Farak |
|---|---|---|---|
| Average | `np.mean(a)` | `df.mean()` | Pandas har column ka alag deta hai aur NaN chhod deta hai |
| Std | `np.std(a)` → **population** (÷ N) | `df.std()` / `describe()` → **sample** (÷ n−1) | isliye Lab 2 me 14.06 vs 14.82. Same chahiye → `np.std(a, ddof=1)` |
| Variance | `np.var(a)` (÷ N) | `df.var()` (÷ n−1) | same farak |
| Size | `arr.shape` | `df.shape` | dono same `(rows, cols)` |
| Mode | ❌ nahi hai → `statistics.mode()` | `s.mode()[0]` | Pandas Series deta hai, isliye `[0]` |
| Ginti (True = 1) | `arr.sum()` | `df.isnull().sum()` | dono me True ko 1 ginte hain |

---

## B. 🏆 Top 25 — sabse zyada use hone wale (pehle inhe pakka karo)

| Rank | Function | Kya karta hai | Library | Freq | Labs | Useful |
|---:|---|---|---|:---:|---|---|
| 1 | `plt.show()` | Ab tak bana graph **screen pe dikhata** hai, phir agle graph ke liye canvas saaf. Har graph ke end me — bhool gaye toh graph nahi dikhega. | Matplotlib | **12** | 1, 2, 6, 8, 11, 13, 14, 15, 16, 18, 19, 20 | ⭐⭐⭐⭐⭐ |
| 2 | `.fit(X, y)` | Training data dekh ke object **seekhta** hai — andar values set hoti hain (line ka slope, tree ke rules, scaler ka mean/std). Kuch print nahi karta; object khud update ho jata hai. | scikit-learn | **9** | 5, 6, 8, 11, 12, 13, 16, 17, 18 | ⭐⭐⭐⭐⭐ |
| 3 | `train_test_split()` | Rows ko shuffle karke **do hisse**: train (model isse seekhega) aur test (baad me check — model ne kabhi nahi dekha). Return order: **X_train, X_test, y_train, y_test**. `test_size` = test ka hissa · `random_state` = har baar same baantwara · `stratify=y` = dono me class ratio same. | scikit-learn | **8** | 3, 5, 6, 8, 11, 12, 13, 16 | ⭐⭐⭐⭐⭐ |
| 4 | `.predict(X)` | Seekhe hue model se **naye X ka answer**: classifier → class, regressor → number. Ek hi row ho tab bhi 2D do: `[[value]]`. | scikit-learn | **8** | 5, 6, 8, 11, 12, 13, 16, 17 | ⭐⭐⭐⭐⭐ |
| 5 | `pd.read_csv()` | CSV file (comma se alag values) padh ke **DataFrame** (Excel jaisi table) banata hai. File ki pehli line = column names. | Pandas | **7** | 1, 3, 5, 6, 8, 11, 15 | ⭐⭐⭐⭐⭐ |
| 6 | `plt.scatter()` | Har (x, y) pe **ek dot** — line nahi. `c=` colour (labels doge toh har class alag colour), `s=` dot ka size, `cmap=` colour scheme, `label=` legend naam. | Matplotlib | **7** | 1, 6, 8, 11, 14, 15, 19 | ⭐⭐⭐⭐⭐ |
| 7 | `.fit_transform(X)` | `fit` + `transform` **ek line me**: data se rule seekho (mean/std, PCs, vocabulary) aur usi data ko badal do. **Training data** pe use hota hai. | scikit-learn | **7** | 3, 11, 13, 14, 17, 18, 19 | ⭐⭐⭐⭐⭐ |
| 8 | `.data / .target / .feature_names / .target_names` | load_xxx() ke dabbe ke andar: `.data` = **X** (features ka array) · `.target` = **y** (labels 0, 1, 2 …) · `.feature_names` = column names · `.target_names` = class names. | scikit-learn | **7** | 7, 12, 13, 14, 16, 18, 19 | ⭐⭐⭐⭐ |
| 9 | `plt.plot()` | x, y ke points ko **line se jodta** hai — trend / curve dikhane ke liye. Sirf ek list do toh x = 0, 1, 2 … . `marker='o'` → points pe gol nishaan, `linestyle='--'` → dashed. | Matplotlib | **6** | 1, 2, 6, 13, 18, 20 | ⭐⭐⭐⭐⭐ |
| 10 | `StandardScaler()` | Har column ko **z-score** me badalta hai: (x − mean) / std → naya mean 0, std 1. Taaki bade numbers wala column (salary) chhote wale (age) ko dabaa na de. | scikit-learn | **6** | 3, 11, 13, 14, 18, 19 | ⭐⭐⭐⭐⭐ |
| 11 | `df.iloc[ ]` | **Position (number) se** rows aur columns chunna: `iloc[ROWS, COLUMNS]`. `:` = sab · `0:3` = 0, 1, 2 (3 nahi) · `[1, 2]` = sirf yeh · `:-1` = last chhod ke · akela number = sirf woh (1D). | Pandas | **5** | 5, 6, 8, 11, 15 | ⭐⭐⭐⭐⭐ |
| 12 | `.values` | Pandas table / column ko **plain NumPy array** bana deta hai (column names hat jaate hain). sklearn ko array dena safe hai. | Pandas | **5** | 5, 6, 8, 11, 15 | ⭐⭐⭐⭐⭐ |
| 13 | `confusion_matrix()` | **Actual (rows) vs Predicted (columns)** ki ginti table. Diagonal = sahi predictions. 2 class me: `[[TN, FP], [FN, TP]]`. | scikit-learn | **5** | 5, 8, 11, 12, 15 | ⭐⭐⭐⭐⭐ |
| 14 | `np.min() / np.max()` | Sabse **chhoti / badi value**. Method form `arr.min()`, `arr.max()` bhi chalta hai. (Value nahi, uski **position** chahiye → `np.argmax`.) | NumPy | **5** | 1, 7, 8, 11, 20 | ⭐⭐⭐⭐ |
| 15 | `np.array()` | Python ki list ko NumPy array me badalta hai. Array pe maths **har element pe ek saath** hota hai — list pe nahi (list × 2 = list do baar repeat; array × 2 = har number double). | NumPy | **4** | 1, 2, 8, 11 | ⭐⭐⭐⭐⭐ |
| 16 | `np.mean()` | **Average** = saare numbers ka jod ÷ kitne numbers. Method form `arr.mean()` bhi bilkul same kaam karta hai. | NumPy | **4** | 1, 2, 6, 20 | ⭐⭐⭐⭐⭐ |
| 17 | `accuracy_score()` | **Sahi predictions ÷ total** (0 se 1). × 100 karo toh %. | scikit-learn | **4** | 12, 13, 16, 17 | ⭐⭐⭐⭐⭐ |
| 18 | `.shape` | Array kitna bada hai — `(rows, columns)` tuple. `shape[0]` = rows (samples), `shape[1]` = columns (features). Attribute hai, `()` nahi lagta. | NumPy | **4** | 8, 11, 14, 18 | ⭐⭐⭐⭐ |
| 19 | `plt.bar()` | Har category ka **ek khada bar**, height = value. Alag-alag cheezon ko compare karne ke liye. | Matplotlib | **4** | 1, 2, 16, 18 | ⭐⭐⭐⭐ |
| 20 | `load_iris()` | sklearn ke andar rakha **Iris dataset** load — CSV file ki zaroorat nahi. Ek 'Bunch' (dict jaisa dabba) deta hai: `.data`, `.target`, names. | scikit-learn | **4** | 7, 12, 13, 14 | ⭐⭐⭐⭐ |
| 21 | `df.describe()` | Har number wale column ke **8 stats ek table me**: count, mean, std, min, 25 %, 50 % (median), 75 %, max. Naye data ko samajhne ka sabse fast tareeka. | Pandas | **3** | 1, 2, 3 | ⭐⭐⭐⭐⭐ |
| 22 | `pd.DataFrame()` | **Table banata hai** — dict se (har key = ek column, value = us column ki list) ya array se (`columns=` me naam do). | Pandas | **3** | 1, 2, 17 | ⭐⭐⭐⭐ |
| 23 | `.transform(X)` | **Pehle seekhe hue rule** se naye data ko badalna — dobara seekhna nahi. Test / new data pe (train ka hi mean/std lagta hai). | scikit-learn | **3** | 11, 13, 17 | ⭐⭐⭐⭐ |
| 24 | `PCA()` | Data ke liye **nayi axes** (principal components) dhundta hai jin par spread (variance) sabse zyada ho, phir data ko pehle k axes pe project karke **features kam** karta hai. `n_components=k` (ya 0.95 → 95 % info jitne). | scikit-learn | **3** | 14, 18, 19 | ⭐⭐⭐⭐ |
| 25 | `.T` | Transpose — rows ko columns aur columns ko rows bana deta hai. Shape (2, 3) ho toh (3, 2) ban jaati hai. | NumPy | **3** | 1, 8, 11 | ⭐⭐⭐ |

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

> Har row me **Kya karta hai** = aasaan explanation + **Syntax** (kaise likhte hain) + **Example** (chhota input → output; saare chala ke check kiye hain).
> NumPy ka function NumPy me, Pandas ka Pandas me — kuch bhi mix nahi. Jahan same naam dono me hai (jaise `mean`, `std`, `var`, `shape`), dono library me **alag-alag row** hai, kyunki use alag hai.


### NumPy


**▸ Array banana / shape**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 1 | `np.array()` | Python ki list ko NumPy array me badalta hai. Array pe maths **har element pe ek saath** hota hai — list pe nahi (list × 2 = list do baar repeat; array × 2 = har number double).<br>**Syntax:** `np.array(list)`<br>**Example:** `np.array([1, 2, 3]) * 2` → `[2 4 6]` | 1, 2, 8, 11 | **L1:** 1D / 2D / 3D arrays banana, maths-stats-matrix exercises<br>**L2:** marks list → array, taaki `(arr - mean) / std` se z-score nikle<br>**L8, L11:** `np.array([X1.ravel(), X2.ravel()]).T` → grid ke saare (x, y) points | **4** | ⭐⭐⭐⭐⭐ |
| 2 | `.shape` | Array kitna bada hai — `(rows, columns)` tuple. `shape[0]` = rows (samples), `shape[1]` = columns (features). Attribute hai, `()` nahi lagta.<br>**Syntax:** `arr.shape`<br>**Example:** `np.array([[1, 2, 3], [4, 5, 6]]).shape` → `(2, 3)` | 8, 11, 14, 18 | **L8, L11:** `.reshape(X1.shape)` → predictions ko grid ke size me laana<br>**L14:** (150, 4) → (150, 2): reduction ka proof<br>**L18:** (1797, 64) → (1797, 40): kitne features bache | **4** | ⭐⭐⭐⭐ |
| 3 | `.T` | Transpose — rows ko columns aur columns ko rows bana deta hai. Shape (2, 3) ho toh (3, 2) ban jaati hai.<br>**Syntax:** `arr.T`<br>**Example:** `np.array([[1, 2], [3, 4]]).T` → `[[1 3] [2 4]]` | 1, 8, 11 | **L1:** `A.T` matrix ka transpose<br>**L8, L11:** (2, N) ko (N, 2) banana — har row ek grid point | **3** | ⭐⭐⭐ |
| 4 | `.ravel()` | Kitne bhi dimension ka array ho, use **ek seedhi line (1D)** me bichha deta hai — row ke baad row.<br>**Syntax:** `arr.ravel()`<br>**Example:** `np.array([[1, 2], [3, 4]]).ravel()` → `[1 2 3 4]` | 8, 11 | **L8:** grid X1, X2 ko flat karke points banana<br>**L11:** grid flat karna + `cm.ravel()` → tn, fp, fn, tp nikalna | **2** | ⭐⭐⭐ |
| 5 | `.reshape()` | Numbers wahi rehte hain, sirf unka **shape** (rows × columns) badalta hai. Total elements same hone chahiye (4 = 2 × 2).<br>**Syntax:** `arr.reshape(rows, cols)`<br>**Example:** `np.array([1, 2, 3, 4]).reshape(2, 2)` → `[[1 2] [3 4]]` | 8, 11 | **L8, L11:** 1D predictions → wapas grid shape (contourf ke liye) | **2** | ⭐⭐⭐ |
| 6 | `np.zeros()` | Diye gaye shape ka array jisme **sab 0.0** ho — 'khaali table' se shuru karne ke liye. Dhyan: shape **tuple** me do → double bracket.<br>**Syntax:** `np.zeros((rows, cols))`<br>**Example:** `np.zeros((2, 3))` → `[[0. 0. 0.] [0. 0. 0.]]` | 20 | **L20:** Q-table (16 states × 4 actions) sab 0 se shuru | **1** | ⭐⭐ |
| 7 | `np.nan` | 'Not a Number' — **missing / khaali value** ka nishaan. Iske saath koi bhi maths karo toh answer bhi `nan` — isliye pehle `fillna` se bharna padta hai.<br>**Syntax:** `np.nan`<br>**Example:** `np.mean([1, np.nan, 3])` → `nan` | 1 | **L1:** jaan-bujh kar missing value daalna → `fillna` practice | **1** | ⭐⭐ |
| 8 | `np.number` | NumPy ke **saare number types** (int, float) ka ek group-naam. Pandas ko batata hai: 'sirf number wale columns chahiye, text wale nahi'.<br>**Syntax:** `include=np.number`<br>**Example:** `pd.DataFrame({"age": [20], "name": ["Ravi"]}).select_dtypes(include=np.number).columns.tolist()` → `['age']` | 3 | **L3:** `select_dtypes(include=np.number)` → sirf numeric columns | **1** | ⭐⭐ |

**▸ Statistics**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 9 | `np.mean()` | **Average** = saare numbers ka jod ÷ kitne numbers. Method form `arr.mean()` bhi bilkul same kaam karta hai.<br>**Syntax:** `np.mean(a)  /  a.mean()`<br>**Example:** `np.mean([2, 4, 6])` → `4.0` | 1, 2, 6, 20 | **L1:** `data.mean()` — array ka average<br>**L2:** marks ka mean (71.6) + z-score formula me<br>**L6:** MAPE = APE (percentage errors) ka mean<br>**L20:** last 50 episodes ka average reward | **4** | ⭐⭐⭐⭐⭐ |
| 10 | `np.median()` | Numbers ko chhote se bade **sort** karke **beech wali** value (even count → beech ki 2 ka average). Ek bahut bada number (outlier) mean ko bigaad deta hai, median ko nahi.<br>**Syntax:** `np.median(a)`<br>**Example:** `np.median([1, 3, 100])` → `3.0` | 1, 2 | **L1:** data ka median<br>**L2:** marks ka median (71.5) | **2** | ⭐⭐⭐⭐ |
| 11 | `np.std()` | **Standard deviation** — numbers average se kitna door-door bikhre hain. Chhota std = sab paas-paas. Default **population** (÷ N); `ddof=1` → **sample** (÷ n−1).<br>**Syntax:** `np.std(a, ddof=1)`<br>**Example:** `np.std([2, 4, 4, 4, 5, 5, 7, 9])` → `2.0` | 1, 2 | **L1:** `data.std()` — array ka std<br>**L2:** population std; `ddof=1` → sample std; z-score me σ | **2** | ⭐⭐⭐⭐ |
| 12 | `np.var()` | **Variance = std²** — spread ko square me naapta hai. Default population (÷ N); `ddof=1` → sample (÷ n−1).<br>**Syntax:** `np.var(a, ddof=1)`<br>**Example:** `np.var([2, 4, 4, 4, 5, 5, 7, 9])` → `4.0` | 2 | **L2:** population variance (197.64) aur sample variance (219.6) | **1** | ⭐⭐⭐ |
| 13 | `np.percentile()` | Woh value jiske **neeche data ka q %** hissa hai. q = 25 → Q1, 50 → median (Q2), 75 → Q3. IQR = Q3 − Q1.<br>**Syntax:** `np.percentile(a, q)`<br>**Example:** `np.percentile([1, 2, 3, 4, 5], 25)` → `2.0` | 2 | **L2:** Q1 (25), Q2 (50), Q3 (75) → IQR = Q3 − Q1 | **1** | ⭐⭐⭐ |
| 14 | `np.min() / np.max()` | Sabse **chhoti / badi value**. Method form `arr.min()`, `arr.max()` bhi chalta hai. (Value nahi, uski **position** chahiye → `np.argmax`.)<br>**Syntax:** `np.max(a)  /  a.max()`<br>**Example:** `np.max([3, 9, 2])` → `9` | 1, 7, 8, 11, 20 | **L1:** data ka min aur max<br>**L7:** Chebyshev distance = `np.max(np.abs(p - q))`<br>**L8, L11:** `X_set[:, 0].min() - 1` … `.max() + 1` → grid ki range<br>**L20:** `np.max(Q[next_state])` → agle state ka best future value | **5** | ⭐⭐⭐⭐ |
| 15 | `np.sum()` | Saari values **jod** deta hai (Σ). True/False array pe lagao toh **True = 1** ginta hai → 'kitne sahi hue' ginne ki trick.<br>**Syntax:** `np.sum(a)  /  a.sum()`<br>**Example:** `np.array([True, False, True]).sum()` → `2` | 7, 11 | **L7:** distance formulas me Σ<br>**L11:** `(y_pred == y_test).sum()` → correct predictions ginna | **2** | ⭐⭐⭐⭐ |
| 16 | `np.cumsum()` | **Running total** — har position pe 'ab tak ka jod'. Aakhri value = poora total.<br>**Syntax:** `np.cumsum(a)`<br>**Example:** `np.cumsum([1, 2, 3, 4])` → `[1 3 6 10]` | 18 | **L18:** cumulative variance (PC1, PC1+PC2, …) | **1** | ⭐⭐ |
| 17 | `np.argmax()` | Sabse badi value **kahan** hai — uska **index (position)** deta hai, value nahi. True/False array pe → **pehle True** ka index.<br>**Syntax:** `np.argmax(a)`<br>**Example:** `np.argmax([3, 9, 2])` → `1` | 18, 20 | **L18:** `np.argmax(cum >= 0.95) + 1` → pehla k jahan 95% variance poora<br>**L20:** `np.argmax(Q[state])` → best action (exploit) | **2** | ⭐⭐⭐ |
| 18 | `np.unique()` | Repeat hata ke sirf **alag-alag values**, sorted order me. Classes ki list nikalne ke liye.<br>**Syntax:** `np.unique(a)`<br>**Example:** `np.unique([2, 1, 2, 1, 1])` → `[1 2]` | 8, 11 | **L8:** classes (1, 2) pe loop → har class ke points alag colour<br>**L11:** classes (0, 1) pe loop → har class ke points alag colour | **2** | ⭐⭐⭐ |

**▸ Maths / Distance**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 19 | `np.abs()` | **Absolute value** — minus sign hata deta hai (distance / error hamesha positive). Poore array pe ek saath.<br>**Syntax:** `np.abs(a)`<br>**Example:** `np.abs([-3, 2, -1])` → `[3 2 1]` | 6, 7 | **L6:** MAPE me \|(pred − actual) / actual\|<br>**L7:** Manhattan / Minkowski / Chebyshev me \|p − q\| | **2** | ⭐⭐⭐⭐ |
| 20 | `np.sqrt()` | **Square root (√)** — number ya array ke har element ka.<br>**Syntax:** `np.sqrt(x)`<br>**Example:** `np.sqrt(25)` → `5.0` | 7 | **L7:** Euclidean = √Σ(p − q)² | **1** | ⭐⭐⭐ |
| 21 | `np.dot()` | Do 1D arrays → **ek number**: (a1·b1 + a2·b2 + …) = dot product. Do 2D arrays → **matrix multiplication** (row × column). Dhyan: `A * B` sirf element-wise hai.<br>**Syntax:** `np.dot(a, b)`<br>**Example:** `np.dot([1, 2, 3], [4, 5, 6])` → `32` | 1, 7 | **L1:** matrix multiply A·B<br>**L7:** cosine ke liye p·q | **2** | ⭐⭐⭐ |
| 22 | `np.linalg.norm()` | Vector ki **length (magnitude)** = √(har value² ka jod) — yaani origin (0, 0) se Euclidean distance. (`linalg` = linear algebra.)<br>**Syntax:** `np.linalg.norm(v)`<br>**Example:** `np.linalg.norm([3, 4])` → `5.0` | 7 | **L7:** cosine ke denominator me ‖p‖ · ‖q‖ | **1** | ⭐⭐ |

**▸ Grid (decision boundary)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 23 | `np.arange()` | **start se stop tak** (stop shamil NAHI), **step** ke gap pe numbers. Python ke `range` jaisa, par decimal step (0.01) bhi chalta hai.<br>**Syntax:** `np.arange(start, stop, step)`<br>**Example:** `np.arange(0, 1, 0.25)` → `[0. 0.25 0.5 0.75]` | 8, 11 | **L8, L11:** min−1 se max+1 tak 0.01 step → grid ki ek axis | **2** | ⭐⭐⭐ |
| 24 | `np.meshgrid()` | x ki list aur y ki list se **poora 2D grid** — har (x, y) jodi. Do arrays deta hai: `X1` (har grid point ka x), `X2` (har grid point ka y).<br>**Syntax:** `X1, X2 = np.meshgrid(xs, ys)`<br>**Example:** `X1, X2 = np.meshgrid([1, 2], [5, 6])` → `X1 = [[1 2] [1 2]], X2 = [[5 5] [6 6]]` | 8, 11 | **L8, L11:** decision boundary ke liye har (x, y) combination | **2** | ⭐⭐⭐ |

**▸ Random (RL)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 25 | `np.random.rand()` | 0 aur 1 ke beech ek **random decimal**. `np.random.rand() < 0.2` ka chance 20 % hota hai → 'kabhi-kabhi' wala decision lene ki trick.<br>**Syntax:** `np.random.rand()`<br>**Example:** `np.random.rand()` → *0.37… (har baar alag)* | 20 | **L20:** `< epsilon` ho toh explore (random action) | **1** | ⭐⭐ |
| 26 | `np.random.choice()` | Options me se **ek random** chunta hai. Sirf number `n` do toh 0 se n−1 me se.<br>**Syntax:** `np.random.choice(n)`<br>**Example:** `np.random.choice(4)` → *0, 1, 2 ya 3 me se koi* | 20 | **L20:** random action (0–3) chunna | **1** | ⭐⭐ |

### Pandas


**▸ Load / Create**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 27 | `pd.read_csv()` | CSV file (comma se alag values) padh ke **DataFrame** (Excel jaisi table) banata hai. File ki pehli line = column names.<br>**Syntax:** `pd.read_csv("file.csv")`<br>**Example:** `pd.read_csv("IRIS.csv").shape` → `(150, 5)` | 1, 3, 5, 6, 8, 11, 15 | **L1:** IRIS.csv (read CSV + mini project)<br>**L3:** iris.csv (Part A), IRIS.csv (Part B)<br>**L5:** IRIS.csv<br>**L6:** salary_data.csv<br>**L8, L15:** Liss_III.csv<br>**L11:** Social_Network_Ads.csv | **7** | ⭐⭐⭐⭐⭐ |
| 28 | `pd.DataFrame()` | **Table banata hai** — dict se (har key = ek column, value = us column ki list) ya array se (`columns=` me naam do).<br>**Syntax:** `pd.DataFrame({"col": [values]})`<br>**Example:** `pd.DataFrame({"Name": ["A", "B"], "Marks": [90, 80]}).shape` → `(2, 2)` | 1, 2, 17 | **L1:** dict `{"Name": [...], "Marks": [...]}` se table<br>**L2:** marks list → table, taaki `describe()` chale<br>**L17:** reviews + sentiment ka table (CSV na ho toh) | **3** | ⭐⭐⭐⭐ |
| 29 | `pd.Series()` | **Ek akela column (1D)** — values + unka index (0, 1, 2 …). DataFrame ka har column andar se ek Series hi hota hai.<br>**Syntax:** `pd.Series(list)`<br>**Example:** `pd.Series([10, 20])` → *0 → 10, 1 → 20 (index → value)* | 1 | **L1:** Series banana ka demo | **1** | ⭐⭐ |

**▸ Explore**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 30 | `df.head()` | Table ki **pehli 5 rows** (`head(n)` → n rows) — data sahi load hua ya nahi, jhat se dekhne ke liye.<br>**Syntax:** `df.head(n=5)`<br>**Example:** `len(pd.read_csv("IRIS.csv").head())` → `5` | 1, 3 | **L1:** CSV sahi load hua? check<br>**L3:** first 5 observations + ek column ki pehli values | **2** | ⭐⭐⭐⭐ |
| 31 | `df.shape / df.columns` | `shape` → (rows, columns); `columns` → saare column names. Dono **attributes** hain — `()` nahi lagta.<br>**Syntax:** `df.shape  /  df.columns`<br>**Example:** `list(pd.read_csv("IRIS.csv").columns)` → `['f1', 'f2', 'f3', 'f4', 'class']` | 3 | **L3:** dataset ka size, column list; split ke baad `X_train.shape` | **1** | ⭐⭐⭐ |
| 32 | `df.describe()` | Har number wale column ke **8 stats ek table me**: count, mean, std, min, 25 %, 50 % (median), 75 %, max. Naye data ko samajhne ka sabse fast tareeka.<br>**Syntax:** `df.describe()`<br>**Example:** `list(pd.read_csv("IRIS.csv").describe().index)` → `['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']` | 1, 2, 3 | **L1:** marks + IRIS ki summary<br>**L2:** marks summary (saare stats cross-check)<br>**L3:** IRIS summary (Part A + Part B) | **3** | ⭐⭐⭐⭐⭐ |
| 33 | `df.select_dtypes()` | **Data type ke hisaab se columns** chhaant'ta hai. `include=np.number` → sirf number wale (text columns hat jaate hain).<br>**Syntax:** `df.select_dtypes(include=np.number)`<br>**Example:** `pd.DataFrame({"age": [20], "city": ["Delhi"]}).select_dtypes(include=np.number).columns.tolist()` → `['age']` | 3 | **L3:** sirf numeric columns (`include=np.number`) | **1** | ⭐⭐ |
| 34 | `df.mean()` | Har column ka **alag-alag average**. NaN (khaali) ko apne aap chhod deta hai. Ek column pe lagao → ek number.<br>**Syntax:** `df.mean()  /  df["col"].mean()`<br>**Example:** `pd.Series([90, np.nan, 95]).mean()` → `92.5` | 1, 3 | **L1:** `df["Marks"].mean()` → missing value bharne ke liye<br>**L3:** har column ka mean + missing fill | **2** | ⭐⭐⭐⭐ |
| 35 | `df.std()` | Har column ka standard deviation — dhyan: Pandas default **sample** (÷ n−1) deta hai, NumPy default population. Isliye dono ka answer thoda alag.<br>**Syntax:** `df.std()`<br>**Example:** `pd.Series([2, 4, 4, 4, 5, 5, 7, 9]).std()` → *2.138 (np.std se 2.0 aata)* | 3 | **L3:** har feature ka standard deviation | **1** | ⭐⭐⭐ |
| 36 | `value_counts()` | Column me **har value kitni baar** aayi — count, bade se chhote order me. `normalize=True` → count ki jagah fraction (0–1). Class balance check ke liye.<br>**Syntax:** `df["col"].value_counts(normalize=False)`<br>**Example:** `pd.Series(["a", "a", "b"]).value_counts()` → *a → 2, b → 1* | 3 | **L3:** class balance: 50 / 50 / 49 + proportions | **1** | ⭐⭐⭐ |

**▸ Select (indexing)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 37 | `df.iloc[ ]` | **Position (number) se** rows aur columns chunna: `iloc[ROWS, COLUMNS]`. `:` = sab · `0:3` = 0, 1, 2 (3 nahi) · `[1, 2]` = sirf yeh · `:-1` = last chhod ke · akela number = sirf woh (1D).<br>**Syntax:** `df.iloc[:, [1, 2]]`<br>**Example:** `pd.read_csv("IRIS.csv").iloc[:, 0:3].shape` → `(150, 3)` | 5, 6, 8, 11, 15 | **L5:** `[:, 0:3]` features, `[:, 4]` class<br>**L6:** `[:, :-1]` = X (last chhod ke), `[:, 1]` = Y<br>**L8:** `[:, [1, 2]]` = Band1, Band2; `[:, 5]` = Target<br>**L11:** `[:, [2, 3]]` = Age, Salary; `[:, 4]` = Purchased<br>**L15:** `[:, [2, 3]]` = Band_2, Band_3; `[:, 5]` = Target | **5** | ⭐⭐⭐⭐⭐ |
| 38 | `.values` | Pandas table / column ko **plain NumPy array** bana deta hai (column names hat jaate hain). sklearn ko array dena safe hai.<br>**Syntax:** `df.values`<br>**Example:** `pd.DataFrame({"a": [1, 2]}).values` → `[[1] [2]]` | 5, 6, 8, 11, 15 | **L5, L6, L8, L11, L15:** iloc ka result → array (sklearn ke liye) | **5** | ⭐⭐⭐⭐⭐ |
| 39 | `df.drop(columns=)` | Diye gaye column **hata ke nayi table** deta hai (original table nahi badalti).<br>**Syntax:** `df.drop(columns="col")`<br>**Example:** `pd.read_csv("IRIS.csv").drop(columns="class").shape` → `(150, 4)` | 3 | **L3:** 'class' hata ke sirf features ka variance | **1** | ⭐⭐⭐ |

**▸ Clean**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 40 | `df.isnull()` | Har cell pe check: **khaali (NaN) hai?** → True/False ki table. Aage `.sum()` lagao → har column me kitne khaali (True = 1).<br>**Syntax:** `df.isnull().sum()`<br>**Example:** `pd.DataFrame({"m": [1, np.nan, 3]}).isnull().sum()` → *m → 1* | 3 | **L3:** har column me kitne missing | **1** | ⭐⭐⭐⭐ |
| 41 | `df.fillna()` | **Khaali (NaN) jagah bhar** deta hai di hui value se — numbers ke liye aksar column ka mean, categories ke liye mode.<br>**Syntax:** `df["col"].fillna(value)`<br>**Example:** `pd.Series([1, np.nan, 3]).fillna(2).tolist()` → `[1.0, 2.0, 3.0]` | 1, 3 | **L1:** NaN ko mean se bharna<br>**L3:** numeric → mean se, species → mode se | **2** | ⭐⭐⭐⭐ |
| 42 | `.mode()[0]` | **Sabse zyada baar** aane wali value. Pandas ka `mode()` ek Series deta hai (tie ho sakti hai), isliye `[0]` se pehli value lete hain.<br>**Syntax:** `df["col"].mode()[0]`<br>**Example:** `pd.Series(["a", "b", "a"]).mode()[0]` → `a` | 3 | **L3:** categorical column (species) ka missing fill | **1** | ⭐⭐ |
| 43 | `df.duplicated()` | Har row: **kya yeh upar wali kisi row ki copy hai?** → True/False. `.sum()` = kitni duplicate rows.<br>**Syntax:** `df.duplicated().sum()`<br>**Example:** `pd.DataFrame({"x": [1, 1, 2]}).duplicated().sum()` → `1` | 3 | **L3:** duplicates ginna (1 mila) | **1** | ⭐⭐⭐ |
| 44 | `df.drop_duplicates()` | Duplicate rows **hata deta hai**, har ek ki sirf pehli copy rakhta hai.<br>**Syntax:** `df = df.drop_duplicates()`<br>**Example:** `pd.DataFrame({"x": [1, 1, 2]}).drop_duplicates().shape` → `(2, 1)` | 3 | **L3:** 150 → 149 rows | **1** | ⭐⭐⭐ |
| 45 | `.apply()` | Column ki **har value pe tumhara function** chalata hai aur results ka naya column deta hai — loop likhne ki zaroorat nahi.<br>**Syntax:** `df["col"].apply(func)`<br>**Example:** `pd.Series(["Hi", "OK"]).apply(str.lower).tolist()` → `['hi', 'ok']` | 17 | **L17:** har review pe `clean_text` lagana | **1** | ⭐⭐⭐ |

**▸ Feature selection**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 46 | `df.var()` | Har column ka **variance** (sample, ÷ n−1). Variance kam = column ki values zyada badalti nahi = us column me **kam information**.<br>**Syntax:** `df.var()`<br>**Example:** `pd.DataFrame({"a": [1, 2, 3], "b": [5, 5, 5]}).var().tolist()` → `[1.0, 0.0]` | 3 | **L3:** kam variance wala feature (f2) hatao | **1** | ⭐⭐ |
| 47 | `df.corr()` | Har do columns ke beech **correlation (−1 se +1)**: +1 = saath-saath badhte · −1 = ek badhe doosra ghate · 0 = koi rishta nahi. Result ek square table.<br>**Syntax:** `df.corr()`<br>**Example:** `pd.DataFrame({"a": [1, 2, 3], "b": [2, 4, 6]}).corr().loc["a", "b"]` → `1.0` | 3 | **L3:** aapas me highly correlated features (f3–f4) pakadna | **1** | ⭐⭐⭐ |
| 48 | `sort_values()` | Values ko **order me** lagata hai; `ascending=False` → bade se chhote.<br>**Syntax:** `s.sort_values(ascending=False)`<br>**Example:** `pd.Series([3, 1, 2]).sort_values(ascending=False).tolist()` → `[3, 2, 1]` | 3 | **L3:** variance / correlation bade se chhote (`ascending=False`) | **1** | ⭐⭐ |
| 49 | `.abs() / .unstack()` | `abs()` → negative ko positive (−0.9 bhi 'strong' rishta hai). `unstack()` → square matrix ko **(row, column) pairs ki lambi list** bana deta hai, taaki filter / sort ho sake.<br>**Syntax:** `corr.abs().unstack()`<br>**Example:** `pd.DataFrame([[1, -0.9], [-0.9, 1]], index=["a", "b"], columns=["a", "b"]).abs().unstack().tolist()` → `[1.0, 0.9, 0.9, 1.0]` | 3 | **L3:** corr matrix → (feature1, feature2) pairs, phir 0.9 se upar filter | **1** | ⭐ |

### Matplotlib


**▸ Graph types**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 50 | `plt.plot()` | x, y ke points ko **line se jodta** hai — trend / curve dikhane ke liye. Sirf ek list do toh x = 0, 1, 2 … . `marker='o'` → points pe gol nishaan, `linestyle='--'` → dashed.<br>**Syntax:** `plt.plot(x, y)`<br>**Example:** `plt.plot([1, 2, 3], [2, 4, 6])` → *seedhi upar jaati line* | 1, 2, 6, 13, 18, 20 | **L1:** line plot<br>**L2:** line graph (temperature)<br>**L6:** regression line (blue)<br>**L13:** har class ka ROC curve + diagonal random line<br>**L18:** cumulative variance curve<br>**L20:** episode vs reward (learning curve) | **6** | ⭐⭐⭐⭐⭐ |
| 51 | `plt.scatter()` | Har (x, y) pe **ek dot** — line nahi. `c=` colour (labels doge toh har class alag colour), `s=` dot ka size, `cmap=` colour scheme, `label=` legend naam.<br>**Syntax:** `plt.scatter(x, y, c=labels, cmap="rainbow")`<br>**Example:** `plt.scatter([1, 2, 3], [3, 1, 2], c=[0, 1, 1])` → *3 dots, 2 colours* | 1, 6, 8, 11, 14, 15, 19 | **L1:** scatter + IRIS mini project (`c=class, cmap='rainbow'`)<br>**L6:** actual data points (red)<br>**L8, L11:** har class ke actual points boundary ke upar<br>**L14:** PC1 vs PC2, class-wise<br>**L15:** clusters (red / blue) + centroids (bade purple)<br>**L19:** UMAP 2D aur PCA 2D points (`c=y`) | **7** | ⭐⭐⭐⭐⭐ |
| 52 | `plt.bar()` | Har category ka **ek khada bar**, height = value. Alag-alag cheezon ko compare karne ke liye.<br>**Syntax:** `plt.bar(names, values)`<br>**Example:** `plt.bar(["A", "B"], [80, 90])` → *2 bars (B lamba)* | 1, 2, 16, 18 | **L1:** bar chart<br>**L2:** subjects ke marks<br>**L16:** har model ki accuracy compare<br>**L18:** har PC ka individual variance (scree) | **4** | ⭐⭐⭐⭐ |
| 53 | `plt.hist()` | Numbers ko **ranges (bins)** me baant ke har range me kitne aaye — data ka shape / distribution dikhata hai.<br>**Syntax:** `plt.hist(data, bins=5)`<br>**Example:** `plt.hist([60, 70, 75, 80, 90], bins=5)` → *5 bars: har range ki ginti* | 1, 2 | **L1, L2:** marks distribution, `bins=5` | **2** | ⭐⭐⭐ |
| 54 | `plt.pie()` | Gol chart — har hissa **poore ka kitna %**. `labels=` naam, `autopct="%1.1f%%"` → har slice pe % likha aata hai.<br>**Syntax:** `plt.pie(values, labels=names, autopct="%1.1f%%")`<br>**Example:** `plt.pie([30, 70], labels=["A", "B"], autopct="%1.1f%%")` → *30.0% / 70.0% slices* | 1, 2 | **L1, L2:** subjects ka share | **2** | ⭐⭐⭐ |
| 55 | `plt.boxplot()` | **Dabba chart:** dabba = Q1 se Q3 (beech ka 50 % data), andar ki line = median, dandiyan = normal range, alag dots = outliers.<br>**Syntax:** `plt.boxplot(data)`<br>**Example:** `plt.boxplot([45, 67, 89, 56, 78])` → *ek dabba + median line* | 2 | **L2:** marks ka spread ek nazar me | **1** | ⭐⭐ |
| 56 | `plt.contourf()` | 2D grid ke har point ko uski value (yahan **predicted class**) ke colour se **bhar** deta hai → rangeen regions ban jaate hain = decision boundary.<br>**Syntax:** `plt.contourf(X1, X2, Z, alpha=0.75, cmap=...)`<br>**Example:** `plt.contourf([[0, 1], [0, 1]])` → *2 rangeen regions* | 8, 11 | **L8, L11:** decision boundary: grid ko predicted class ke colour se | **2** | ⭐⭐⭐ |

**▸ Layout / Show**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 57 | `plt.subplot()` | Ek figure ko **rows × columns ke khaano** me baant ke `index` wale khaane me agla plot banata hai. `(1, 2, 1)` = 1 row, 2 columns, pehla khaana.<br>**Syntax:** `plt.subplot(rows, cols, index)`<br>**Example:** `plt.subplot(1, 2, 1)` → *left wala khaana active* | 19 | **L19:** `(1, 2, 1)` UMAP aur `(1, 2, 2)` PCA side-by-side | **1** | ⭐⭐ |
| 58 | `plt.show()` | Ab tak bana graph **screen pe dikhata** hai, phir agle graph ke liye canvas saaf. Har graph ke end me — bhool gaye toh graph nahi dikhega.<br>**Syntax:** `plt.show()`<br>**Example:** `plt.show()` → *graph window khulti hai* | 1, 2, 6, 8, 11, 13, 14, 15, 16, 18, 19, 20 | **L1, L2, L6, L8, L11, L13, L14, L15, L16, L18, L19, L20:** har plot ke end me | **12** | ⭐⭐⭐⭐⭐ |
| 59 | `ListedColormap()` | **Apni pasand ke colours** ki list se colormap banata hai (`matplotlib.colors` se import). `cmap(i)` → list ka i-th colour.<br>**Syntax:** `ListedColormap(("red", "green"))`<br>**Example:** `ListedColormap(("red", "green"))(1)` → *green ka RGBA (0, 0.5, 0, 1)* | 8, 11 | **L8:** ('blue', 'darkorange') — 2 classes ke 2 colours<br>**L11:** ('red', 'green') — 2 classes ke 2 colours | **2** | ⭐⭐ |

### scikit-learn


**▸ sklearn.datasets**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 60 | `load_iris()` | sklearn ke andar rakha **Iris dataset** load — CSV file ki zaroorat nahi. Ek 'Bunch' (dict jaisa dabba) deta hai: `.data`, `.target`, names.<br>**Syntax:** `iris = load_iris()`<br>**Example:** `load_iris().data.shape` → `(150, 4)` | 7, 12, 13, 14 | **L7:** 2 points chunne ke liye data<br>**L12, L13:** classification data<br>**L14:** PCA ke liye 4-feature data | **4** | ⭐⭐⭐⭐ |
| 61 | `load_breast_cancer()` | Built-in **breast cancer dataset** — 569 patients, 30 measurements, 2 classes (0 = malignant, 1 = benign).<br>**Syntax:** `data = load_breast_cancer()`<br>**Example:** `load_breast_cancer().data.shape` → `(569, 30)` | 16 | **L16:** ensemble models compare karne ke liye | **1** | ⭐⭐ |
| 62 | `load_digits()` | Built-in **handwritten digits** — har image 8×8 = 64 pixels (features), 1797 images, 10 classes (0–9). 'Bada dataset' ke liye.<br>**Syntax:** `digits = load_digits()`<br>**Example:** `load_digits().data.shape` → `(1797, 64)` | 18, 19 | **L18:** bada data PCA ke liye<br>**L19:** bada data UMAP ke liye | **2** | ⭐⭐ |
| 63 | `.data / .target / .feature_names / .target_names` | load_xxx() ke dabbe ke andar: `.data` = **X** (features ka array) · `.target` = **y** (labels 0, 1, 2 …) · `.feature_names` = column names · `.target_names` = class names.<br>**Syntax:** `X = iris.data;  y = iris.target`<br>**Example:** `load_iris().target_names` → `['setosa' 'versicolor' 'virginica']` | 7, 12, 13, 14, 16, 18, 19 | **L7:** `.data` = points, `.feature_names` print<br>**L12:** X, y + feature/class names print<br>**L13:** X, y; `.target_names` ROC labels ke liye<br>**L14:** X, y; names print + plot legend<br>**L16:** X, y<br>**L18:** `.data` = X<br>**L19:** X, y (y se colour) | **7** | ⭐⭐⭐⭐ |

**▸ sklearn.model_selection**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 64 | `train_test_split()` | Rows ko shuffle karke **do hisse**: train (model isse seekhega) aur test (baad me check — model ne kabhi nahi dekha). Return order: **X_train, X_test, y_train, y_test**. `test_size` = test ka hissa · `random_state` = har baar same baantwara · `stratify=y` = dono me class ratio same.<br>**Syntax:** `train_test_split(X, y, test_size=0.25, random_state=0)`<br>**Example:** `a, b = train_test_split(list(range(10)), test_size=0.3)` → *a me 7, b me 3 items* | 3, 5, 6, 8, 11, 12, 13, 16 | **L3:** 80:20, `random_state=42`, `stratify=Y`<br>**L5:** 75:25 (random_state nahi → har run alag)<br>**L6:** `test_size=1/3`, `random_state=0` → 20 / 10<br>**L8, L11:** 75:25, `random_state=0` → 300 / 100<br>**L12, L13:** 80:20, `random_state=42`, `stratify=y`<br>**L16:** 67:33, `random_state=42`, `stratify=y` | **8** | ⭐⭐⭐⭐⭐ |

**▸ sklearn.preprocessing**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 65 | `StandardScaler()` | Har column ko **z-score** me badalta hai: (x − mean) / std → naya mean 0, std 1. Taaki bade numbers wala column (salary) chhote wale (age) ko dabaa na de.<br>**Syntax:** `sc = StandardScaler();  sc.fit_transform(X)`<br>**Example:** `StandardScaler().fit_transform([[1], [2], [3]]).ravel()` → `[-1.22 0. 1.22]` | 3, 11, 13, 14, 18, 19 | **L3:** standardization demo<br>**L11:** Age vs Salary ek scale pe (boundary plot)<br>**L13:** SVM se pehle scaling<br>**L14, L18:** PCA se pehle scaling<br>**L19:** UMAP / PCA se pehle scaling | **6** | ⭐⭐⭐⭐⭐ |
| 66 | `MinMaxScaler()` | Har column ko **0 se 1** ke beech laata hai: (x − min) / (max − min). Sabse chhota → 0, sabse bada → 1.<br>**Syntax:** `MinMaxScaler().fit_transform(X)`<br>**Example:** `MinMaxScaler().fit_transform([[10], [20], [30]]).ravel()` → `[0. 0.5 1.]` | 3 | **L3:** normalization demo | **1** | ⭐⭐⭐ |
| 67 | `label_binarize()` | Class labels ko **one-hot** banata hai: har class ka alag 0/1 column (jis class ka hai wahan 1). ROC me 'yeh class vs baaki' ke liye.<br>**Syntax:** `label_binarize(y, classes=[0, 1, 2])`<br>**Example:** `label_binarize([0, 2], classes=[0, 1, 2])` → `[[1 0 0] [0 0 1]]` | 13 | **L13:** y (0, 1, 2) → 3 columns, ROC/AUC (One-vs-Rest) ke liye | **1** | ⭐⭐ |

**▸ Common methods (har sklearn object pe)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 68 | `.fit(X, y)` | Training data dekh ke object **seekhta** hai — andar values set hoti hain (line ka slope, tree ke rules, scaler ka mean/std). Kuch print nahi karta; object khud update ho jata hai.<br>**Syntax:** `model.fit(X_train, y_train)`<br>**Example:** `LinearRegression().fit([[1], [2]], [2, 4]).coef_` → `[2.]` | 5, 6, 8, 11, 12, 13, 16, 17, 18 | **L5:** ANN train<br>**L6:** best-fit line seekhna<br>**L8:** logistic model train<br>**L11:** kNN train (2 baar: unscaled + scaled)<br>**L12:** Naive Bayes train<br>**L13:** SVM train<br>**L16:** loop me har model train<br>**L17:** TF-IDF features pe sentiment model<br>**L18:** `PCA()` fit → saare PCs ka variance | **9** | ⭐⭐⭐⭐⭐ |
| 69 | `.predict(X)` | Seekhe hue model se **naye X ka answer**: classifier → class, regressor → number. Ek hi row ho tab bhi 2D do: `[[value]]`.<br>**Syntax:** `y_pred = model.predict(X_test)`<br>**Example:** `LinearRegression().fit([[1], [2]], [2, 4]).predict([[5]])` → `[10.]` | 5, 6, 8, 11, 12, 13, 16, 17 | **L5:** test flowers ki class<br>**L6:** test salary + line ke liye train pe bhi<br>**L8, L11:** test class + grid ki class (boundary)<br>**L12, L13:** test class<br>**L16:** har model ka test prediction<br>**L17:** training reviews + new reviews ka sentiment | **8** | ⭐⭐⭐⭐⭐ |
| 70 | `.fit_transform(X)` | `fit` + `transform` **ek line me**: data se rule seekho (mean/std, PCs, vocabulary) aur usi data ko badal do. **Training data** pe use hota hai.<br>**Syntax:** `X_train = sc.fit_transform(X_train)`<br>**Example:** `StandardScaler().fit_transform([[0], [10]]).ravel()` → `[-1. 1.]` | 3, 11, 13, 14, 17, 18, 19 | **L3:** StandardScaler & MinMaxScaler<br>**L11, L13:** X_train scale<br>**L14:** scale + PCA(2)<br>**L17:** text → TF-IDF matrix<br>**L18:** scale + PCA(k)<br>**L19:** scale + UMAP + PCA | **7** | ⭐⭐⭐⭐⭐ |
| 71 | `.transform(X)` | **Pehle seekhe hue rule** se naye data ko badalna — dobara seekhna nahi. Test / new data pe (train ka hi mean/std lagta hai).<br>**Syntax:** `X_test = sc.transform(X_test)`<br>**Example:** `sc = StandardScaler().fit([[0], [10]]);  sc.transform([[20]])` → `[[3.]]` | 11, 13, 17 | **L11, L13:** X_test ko train ke mean/std se scale<br>**L17:** new reviews → same vocabulary ka TF-IDF | **3** | ⭐⭐⭐⭐ |
| 72 | `.fit_predict(X)` | **Clustering** ke liye: groups seekho aur har point ka group number (0, 1, …) ek saath lo. Paas-paas wale points ko same number milta hai.<br>**Syntax:** `labels = kmeans.fit_predict(X)`<br>**Example:** `KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict([[1], [2], [10], [11]])` → `[1 1 0 0]` | 15 | **L15:** har pixel ka cluster number (0, 1, …) | **1** | ⭐⭐⭐ |
| 73 | `.predict_proba(X)` | Class ki jagah **har class ki probability** deta hai (har row ka sum = 1). ROC / AUC ko yahi scores chahiye.<br>**Syntax:** `y_prob = model.predict_proba(X_test)`<br>**Example:** `LogisticRegression().fit([[0], [10]], [0, 1]).predict_proba([[5]])` → `[[0.5 0.5]]` | 13 | **L13:** ROC / AUC ke liye scores | **1** | ⭐⭐ |

**▸ Learned attributes (`_` pe khatam — fit ke BAAD milte hain)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 74 | `explained_variance_ratio_` | PCA ke baad: **har principal component ne total information (variance) ka kitna hissa** pakda. Saare components ka sum = 1 (100 %).<br>**Syntax:** `pca.explained_variance_ratio_`<br>**Example:** `PCA(n_components=2).fit(load_iris().data).explained_variance_ratio_` → `[0.925 0.053]` | 14, 18 | **L14:** PC1 = 72.96 %, PC2 = 22.85 %<br>**L18:** har PC ka % → cumsum | **2** | ⭐⭐⭐ |
| 75 | `cluster_centers_` | K-Means ke baad **har cluster ka centre (centroid)** = us group ke points ka average. Shape (K, features).<br>**Syntax:** `kmeans.cluster_centers_`<br>**Example:** `KMeans(n_clusters=2, n_init=10, random_state=0).fit([[1], [3], [10], [12]]).cluster_centers_.ravel()` → `[11. 2.]` | 15 | **L15:** centroids plot karna | **1** | ⭐⭐ |
| 76 | `inertia_` | K-Means ka 'kitna tight' score: **har point ka apne centroid se distance² ka total** (WCSS). Kam = behtar; K badhao toh ghatta hai.<br>**Syntax:** `kmeans.inertia_`<br>**Example:** `KMeans(n_clusters=2, n_init=10, random_state=0).fit([[1], [3], [10], [12]]).inertia_` → `4.0` | 15 | **L15:** K badhao → inertia ghatega; elbow se best K | **1** | ⭐⭐ |

**▸ Models (supervised)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 77 | `MLPClassifier()` | **Neural network** classifier: input → hidden layers (neurons) → output. `fit` ke andar backpropagation se weights seekhta hai. `hidden_layer_sizes=(10, 10, 10)` = 3 layers × 10 neurons; `max_iter` = seekhne ke rounds.<br>**Syntax:** `MLPClassifier(hidden_layer_sizes=(10, 10, 10), max_iter=1000)`<br>**Example:** `MLPClassifier(hidden_layer_sizes=(5,), max_iter=2000, random_state=0).fit([[0], [1], [9], [10]], [0, 0, 1, 1]).predict([[0], [10]])` → `[0 1]` | 5 | **L5:** `hidden_layer_sizes=(10, 10, 10)`, `max_iter=1000` | **1** | ⭐⭐⭐ |
| 78 | `LinearRegression()` | Data me **sabse best seedhi line** `y = b0 + b1·x` fit karta hai (jisme error² sabse kam). `coef_` = slope b1, `intercept_` = b0. Output = number.<br>**Syntax:** `LinearRegression()`<br>**Example:** `LinearRegression().fit([[1], [2], [3]], [3, 5, 7]).predict([[4]])` → `[9.]` | 6 | **L6:** experience → salary | **1** | ⭐⭐⭐⭐ |
| 79 | `LogisticRegression()` | Naam me 'regression' par kaam **classification**: score z = b0 + b1·x → **sigmoid** 1/(1+e^−z) → probability (0–1) → 0.5 se upar toh class 1.<br>**Syntax:** `LogisticRegression(random_state=0)`<br>**Example:** `LogisticRegression().fit([[1], [2], [8], [9]], [0, 0, 1, 1]).predict([[0], [10]])` → `[0 1]` | 8, 17 | **L8:** `random_state=0`, bands → class 1/2<br>**L17:** TF-IDF → Positive / Negative | **2** | ⭐⭐⭐⭐ |
| 80 | `KNeighborsClassifier()` | Naye point ke **k sabse paas wale** training points dekhta hai; unme jo class zyada → wahi answer (majority vote). `metric='minkowski', p=2` = Euclidean distance.<br>**Syntax:** `KNeighborsClassifier(n_neighbors=11, metric="minkowski", p=2)`<br>**Example:** `KNeighborsClassifier(n_neighbors=3).fit([[1], [2], [3], [10], [11]], [0, 0, 0, 1, 1]).predict([[2.5], [10.5]])` → `[0 1]` | 11 | **L11:** `n_neighbors=11, metric='minkowski', p=2` (p=2 = Euclidean) | **1** | ⭐⭐⭐ |
| 81 | `GaussianNB()` | **Bayes theorem** pe based: har class me har feature ka mean/variance (bell curve) seekhta hai; naye point ke liye jis class ki probability sabse zyada → answer. 'Naive' = features ko independent maan leta hai.<br>**Syntax:** `GaussianNB()`<br>**Example:** `GaussianNB().fit([[1], [2], [8], [9]], [0, 0, 1, 1]).predict([[1.5], [8.5]])` → `[0 1]` | 12 | **L12:** Iris classify | **1** | ⭐⭐⭐ |
| 82 | `SVC()` | **Support Vector Machine**: classes ke beech **sabse chauda gap (margin)** wali boundary. `kernel='rbf'` → curved boundary; `probability=True` → `predict_proba` chalu.<br>**Syntax:** `SVC(kernel="rbf", probability=True)`<br>**Example:** `SVC().fit([[1], [2], [8], [9]], [0, 0, 1, 1]).predict([[0], [10]])` → `[0 1]` | 13 | **L13:** `kernel='rbf', probability=True` (predict_proba ke liye zaroori) | **1** | ⭐⭐⭐ |
| 83 | `DecisionTreeClassifier()` | **Yes/No sawaalon ka ped**: 'feature ≤ value?' se data ko baar-baar todta hai jab tak har group saaf na ho jaaye. Akela tree jaldi overfit karta hai.<br>**Syntax:** `DecisionTreeClassifier(random_state=42)`<br>**Example:** `DecisionTreeClassifier().fit([[1], [2], [8], [9]], [0, 0, 1, 1]).predict([[3], [7]])` → `[0 1]` | 16 | **L16:** baseline single model + Bagging ka base estimator | **1** | ⭐⭐⭐ |
| 84 | `BaggingClassifier() / RandomForestClassifier()` | **Bagging family:** data ke random samples pe kai trees **alag-alag (parallel)** train → sabka **vote**. Random Forest = bagging + har split pe random features. Overfitting (variance) kam. `n_estimators` = kitne trees.<br>**Syntax:** `RandomForestClassifier(n_estimators=20, random_state=42)`<br>**Example:** `RandomForestClassifier(n_estimators=20, random_state=0).fit([[1], [2], [8], [9]], [0, 0, 1, 1]).predict([[0], [10]])` → `[0 1]` | 16 | **L16:** `n_estimators=20` — variance kam | **1** | ⭐⭐ |
| 85 | `AdaBoostClassifier() / GradientBoostingClassifier()` | **Boosting family:** trees **ek ke baad ek (sequential)**; har naya tree pichhle ki **galtiyon** pe focus karta hai (AdaBoost: galat points ka weight badhao; Gradient Boosting: bacha hua error fit karo). Bias kam.<br>**Syntax:** `AdaBoostClassifier(n_estimators=20, random_state=42)`<br>**Example:** `AdaBoostClassifier(n_estimators=20, random_state=0).fit([[1], [2], [8], [9]], [0, 0, 1, 1]).predict([[0], [10]])` → `[0 1]` | 16 | **L16:** `n_estimators=20` — bias kam | **1** | ⭐⭐ |

**▸ Models (unsupervised / transformers)**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 86 | `KMeans()` | **Bina labels** ke data ko K groups me baantta hai: K centroids rakho → har point nearest centroid ke group me → centroid = group ka mean → repeat. `init='k-means++'` = achhe starting centroids.<br>**Syntax:** `KMeans(n_clusters=2, init="k-means++", random_state=42)`<br>**Example:** `KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict([[1], [2], [10], [11]])` → `[1 1 0 0]` | 15 | **L15:** `n_clusters=2, init='k-means++'` + K = 2…5 loop | **1** | ⭐⭐⭐ |
| 87 | `PCA()` | Data ke liye **nayi axes** (principal components) dhundta hai jin par spread (variance) sabse zyada ho, phir data ko pehle k axes pe project karke **features kam** karta hai. `n_components=k` (ya 0.95 → 95 % info jitne).<br>**Syntax:** `PCA(n_components=2)`<br>**Example:** `PCA(n_components=2).fit_transform(load_iris().data).shape` → `(150, 2)` | 14, 18, 19 | **L14:** `n_components=2` (4 → 2)<br>**L18:** `PCA()` full + `PCA(n_components=k)`<br>**L19:** `n_components=2` — UMAP se compare | **3** | ⭐⭐⭐⭐ |
| 88 | `TfidfVectorizer()` | **Text → numbers.** Har unique word = ek column; value = TF (word is review me kitni baar) × IDF (word kitne kam reviews me — rare word zyada important). Common words ka weight kam.<br>**Syntax:** `vec = TfidfVectorizer();  vec.fit_transform(texts)`<br>**Example:** `TfidfVectorizer().fit_transform(["good phone", "bad phone"]).shape` → *(2, 3) — words: bad, good, phone* | 17 | **L17:** cleaned reviews → numeric matrix | **1** | ⭐⭐ |

**▸ sklearn.metrics**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 89 | `confusion_matrix()` | **Actual (rows) vs Predicted (columns)** ki ginti table. Diagonal = sahi predictions. 2 class me: `[[TN, FP], [FN, TP]]`.<br>**Syntax:** `confusion_matrix(y_test, y_pred)`<br>**Example:** `confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1])` → `[[1 1] [0 2]]` | 5, 8, 11, 12, 15 | **L5:** 3×3 (3 classes) → OA<br>**L8:** 2×2 → OA<br>**L11:** 2×2 → TN, FP, FN, TP + OA<br>**L12:** 3×3 print<br>**L15:** clusters vs true classes (labels +1 karke) → OA | **5** | ⭐⭐⭐⭐⭐ |
| 90 | `accuracy_score()` | **Sahi predictions ÷ total** (0 se 1). × 100 karo toh %.<br>**Syntax:** `accuracy_score(y_test, y_pred)`<br>**Example:** `accuracy_score([0, 0, 1, 1], [0, 1, 1, 1])` → `0.75` | 12, 13, 16, 17 | **L12, L13:** accuracy (96.67 %)<br>**L16:** har model ki accuracy<br>**L17:** training accuracy | **4** | ⭐⭐⭐⭐⭐ |
| 91 | `precision_score() / recall_score()` | **Precision** = TP / (TP + FP): model ne jitne 'haan' bole, unme kitne sach. **Recall** = TP / (TP + FN): asli 'haan' me se kitne pakde. Multi-class: `average='macro'` = har class ka nikal ke simple average.<br>**Syntax:** `precision_score(y_test, y_pred, average="macro")`<br>**Example:** `precision_score([0, 0, 1, 1], [0, 1, 1, 1]), recall_score([0, 0, 1, 1], [0, 1, 1, 1])` → `(0.667, 1.0)` | 12 | **L12:** `average='macro'` (3 classes ka average), `zero_division=0` | **1** | ⭐⭐⭐ |
| 92 | `classification_report()` | Har class ke **precision, recall, f1-score, support** (kitne samples) + overall accuracy ki **ready-made text table**. `print()` karke dekho.<br>**Syntax:** `print(classification_report(y_test, y_pred))`<br>**Example:** `classification_report([0, 0, 1, 1], [0, 1, 1, 1])` → *text table (precision, recall, f1, support)* | 12 | **L12:** `target_names=iris.target_names` | **1** | ⭐⭐⭐ |
| 93 | `mean_squared_error() / mean_absolute_error()` | Regression ki galti. **MAE** = \|actual − predicted\| ka average (seedhi average galti). **MSE** = galti² ka average (badi galti ko zyada saza). **RMSE** = √MSE (wapas original unit me).<br>**Syntax:** `mean_squared_error(y_test, y_pred)`<br>**Example:** `mean_squared_error([3, 5], [4, 7]), mean_absolute_error([3, 5], [4, 7])` → `(2.5, 1.5)` | 6 | **L6:** MSE (→ RMSE = MSE ** 0.5) aur MAE | **1** | ⭐⭐⭐ |
| 94 | `r2_score()` | Model ne y ka **kitna badlav samjha**: 1 = perfect · 0 = sirf average bolne jitna · negative = average se bhi bura.<br>**Syntax:** `r2_score(y_test, y_pred)`<br>**Example:** `r2_score([1, 2, 3], [1, 2, 3])` → `1.0` | 6 | **L6:** R² = 0.975 | **1** | ⭐⭐⭐ |
| 95 | `roc_curve()` | Alag-alag thresholds pe **(FPR, TPR) points** nikalta hai — inhe plot karo toh ROC curve. Input: true 0/1 labels + scores (probabilities). Returns `fpr, tpr, thresholds`.<br>**Syntax:** `fpr, tpr, thr = roc_curve(y_true, y_score)`<br>**Example:** `fpr, tpr, thr = roc_curve([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])` → `fpr = [0. 0. 0.5 0.5 1.], tpr = [0. 0.5 0.5 1. 1.]` | 13 | **L13:** har class ka ROC curve | **1** | ⭐⭐ |
| 96 | `auc()` | Kisi bhi curve (x, y points) ke **neeche ka area**. ROC ke fpr, tpr do → AUC: 1 = perfect, 0.5 = random guess.<br>**Syntax:** `auc(fpr, tpr)`<br>**Example:** `auc([0, 0, 1], [0, 1, 1])` → `1.0` | 13 | **L13:** har class ka AUC (legend me) | **1** | ⭐⭐ |
| 97 | `roc_auc_score()` | True labels + scores se **seedha AUC number** (curve banane ki zaroorat nahi). Multi-class: `multi_class='ovr', average='macro'`.<br>**Syntax:** `roc_auc_score(y_true, y_prob, multi_class="ovr")`<br>**Example:** `roc_auc_score([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])` → `0.75` | 13 | **L13:** `average='macro', multi_class='ovr'` → 0.9967 | **1** | ⭐⭐ |

### UMAP (umap-learn)


**▸ umap**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 98 | `umap.UMAP()` | **Non-linear** dimension reduction: har point ke paas wale neighbours ka graph banata hai, phir 2D me aisa layout dhundta hai jisme **neighbours paas hi rahein**. `n_neighbors` = kitne neighbours dekhe · `min_dist` = points kitne tight pack · `n_components` = output dims.<br>**Syntax:** `umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2)`<br>**Example:** `umap.UMAP(n_components=2, random_state=42).fit_transform(load_digits().data).shape` → `(1797, 2)` | 19 | **L19:** `n_neighbors=15, min_dist=0.1, n_components=2` | **1** | ⭐⭐ |

### Python std-lib (import karna padta hai)


**▸ statistics / re**

| # | Function | Kya karta hai | Labs | Har lab me use | Freq | Useful |
|---:|---|---|---|---|:---:|---|
| 99 | `statistics.mode()` | List me **sabse zyada baar** aane wali value. NumPy me mode function nahi hai, isliye Python ka `statistics` module.<br>**Syntax:** `mode(data)`<br>**Example:** `mode([2, 4, 5, 5, 6])` → `5` | 2 | **L2:** mode (NumPy me mode nahi hota) | **1** | ⭐⭐ |
| 100 | `re.sub()` | **Regex pattern** se match hone wale saare hisse dhoondh ke **replace** kar deta hai: `re.sub(pattern, replace_with, text)`. `''` (khaali) se replace = hata dena.<br>**Syntax:** `re.sub(pattern, "", text)`<br>**Example:** `re.sub(r'[^\w\s]', '', "Wow!! great, product.")` → `Wow great product` | 17 | **L17:** `[^\w\s]` → punctuation hatao, `\d+` → numbers hatao | **1** | ⭐⭐⭐ |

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

**Trick:** family (ghar) ka naam kaam se socho — poori list **Pattern 1** me hai.

[🏠 Index](README.md)

