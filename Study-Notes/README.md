# 🌙 ML Lab — One-Night Study Notes (Hinglish)

> **Target labs:** 1, 2, 3, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20
> **Goal:** raat bhar me har program ka **flow + functions** samajh ke khud code likh paana.

## 📂 Files

| # | File | Kya hai | Core functions (yaad karne layak) |
|---|---|---|---|
| ⭐ | [00_Functions_Master.md](00_Functions_Master.md) | **Pehle yeh.** 12 patterns (samjho → code → labs) + saare library functions ki table (aasaan explanation, syntax, example, labs, use, frequency, usefulness) | — |
| 1 | [Lab 01 — NumPy, Pandas, Matplotlib basics](Lab-01_NumPy-Pandas-Matplotlib-Basics.md) | arrays, tables, 5 graph types | `np.array`, `pd.DataFrame`, `read_csv`, `describe`, `plt.plot/bar/hist/pie/scatter` |
| 2 | [Lab 02 — Basic Statistics](Lab-02_Basic-Statistics.md) | mean … z-score + 5 graphs | `np.mean/median/percentile/var/std`, `mode`, `plt.boxplot` |
| 3 | [Lab 03 — Preprocessing + Feature Selection](Lab-03_Data-Preprocessing-Feature-Selection.md) | clean → scale → split; variance + correlation | `drop_duplicates`, `isnull`, `fillna`, `StandardScaler`, `MinMaxScaler`, `var`, `corr` |
| 5 | [Lab 05 — ANN (Backpropagation)](Lab-05_ANN-Backpropagation.md) | MLP on IRIS + OA | `MLPClassifier`, `confusion_matrix` |
| 6 | [Lab 06 — Simple Linear Regression](Lab-06_Simple-Linear-Regression.md) | salary vs experience + 5 metrics | `LinearRegression`, `mean_squared_error`, `r2_score` |
| 7 | [Lab 07 — Distance Measures](Lab-07_Distance-Measures.md) | 6 distances, menu program | `np.sqrt/sum/abs/max/dot`, `np.linalg.norm` |
| 8 | [Lab 08 — Logistic Regression](Lab-08_Logistic-Regression.md) | LISS-III, OA, decision boundary | `LogisticRegression`, `np.meshgrid`, `plt.contourf` |
| 11 | [Lab 11 — kNN](Lab-11_kNN-Classification.md) | correct/wrong, TN/FP/FN/TP, boundary | `KNeighborsClassifier`, `StandardScaler`, `cm.ravel()` |
| 12 | [Lab 12 — Naive Bayes](Lab-12_Naive-Bayes.md) | accuracy, precision, recall | `GaussianNB`, `precision_score`, `classification_report` |
| 13 | [Lab 13 — SVM + ROC/AUC](Lab-13_SVM-ROC-AUC.md) | accuracy, AUC, ROC curves | `SVC`, `label_binarize`, `predict_proba`, `roc_curve`, `auc` |
| 14 | [Lab 14 — PCA](Lab-14_PCA-Feature-Reduction.md) | 4 → 2 features | `PCA`, `explained_variance_ratio_` |
| 15 | [Lab 15 — K-Means](Lab-15_K-Means-Clustering.md) | clusters, centroids, varying K | `KMeans`, `fit_predict`, `cluster_centers_`, `inertia_` |
| 16 | [Lab 16 — Ensemble (Bagging vs Boosting)](Lab-16_Ensemble-Bagging-Boosting.md) | 5 models compare | `RandomForestClassifier`, `AdaBoostClassifier`, … |
| 17 | [Lab 17 — Text + Sentiment](Lab-17_Text-Preprocessing-Sentiment.md) | clean text → TF-IDF → predict | `re.sub`, `apply`, `TfidfVectorizer` |
| 18 | [Lab 18 — PCA on large data](Lab-18_PCA-Large-Dataset.md) | 95 % variance rule | `np.cumsum`, `np.argmax`, `PCA()` |
| 19 | [Lab 19 — UMAP](Lab-19_UMAP-Dimensionality-Reduction.md) | UMAP vs PCA | `umap.UMAP`, `plt.subplot` |
| 20 | [Lab 20 — Q-Learning](Lab-20_Reinforcement-Learning-Q-Learning.md) | GridWorld agent | `np.zeros`, `np.random.rand/choice`, `np.argmax` |

## ⏰ Raat ka plan (~6 ghante) — number ke order me nahi, **family** ke order me padho

Ek family ke labs ka code 70–90 % same hai — ek samjha toh baaki jaldi.

| Time | Padho | Kyun is order me |
|---|---|---|
| 0:00 – 0:45 | **00_Functions_Master** → Section A (12 patterns) + B (Top 25) | poore lab ka DNA |
| 0:45 – 1:30 | Lab **1 → 2 → 3** | NumPy / Pandas / Matplotlib ki neev |
| 1:30 – 2:45 | Lab **6 → 5 → 8 → 11** | CSV + `iloc` + supervised skeleton; 8 & 11 ka boundary code same |
| 2:45 – 3:45 | Lab **12 → 13 → 16** | `load_xxx()` + split family; metrics |
| 3:45 – 4:45 | Lab **14 → 18 → 19 → 15** | PCA family (scale → fit_transform) + clustering |
| 4:45 – 5:30 | Lab **7 → 17 → 20** | standalone: formulas, text, RL |
| 5:30 – 6:00 | **Revision:** master Top 25 + bina dekhe Lab 6, 11, 13 likho | yaad pakka |

## 📖 Har lab file kaise padhein (≈ 15 min / lab)

1. **Ek line me** + section 1 padho → program kya karta hai (2 min)
2. **Section 2** → kaunse functions aur kyun (3 min)
3. **Section 4 — flow diagram** dhyan se dekho; har box = code ki 1–2 lines (3 min)
4. **File band karo, sirf diagram yaad karke code likho** (5 min)
5. **Section 6 — "Self-check code"** khol ke match karo (2 min)

**Diagram colours (har lab me same matlab):**
🟦 Load / Data · 🟨 Prepare (split, scale, clean) · 🟩 Model / Core logic · 🟥 Evaluate / Result · 🟪 Plot · ⬜ Start / End / Input

## ⚠️ Record PDF vs yeh notes — zaroori baatein

- **Lab 1–15** ka code tumhare `ML_Lab_Record_1-15.pdf` se liya hai (record ke numbers se match karke check kiya). Bas path simple kiye (`IRIS.csv`) aur faltu imports hataye.
- **Lab 3:** record me `species` bhi X me chala gaya (X_train shape `(119, 5)`) — note me sahi tareeka likha hai.
- **Lab 11:** aim ke liye correct/wrong count + `tn, fp, fn, tp` wali lines `[ADDED]` mark karke jodi hain.
- **Lab 15:** record me OA **0.75 %** aaya tha (label mismatch bug) → `y_pred + 1` se fix → **97.75 %**. Aim ka "varying K" loop bhi `[ADDED]`.
- **Lab 16–20** record PDF me nahi hain → repo ke `Experiment-16…20` ka logic lekar exam-style (simple, `plt.show()`, built-in datasets) version banaya. Har file me "Source note" hai.
- Saare 17 programs run karke verify kiye gaye hain (Python 3.13, scikit-learn 1.9).

## 🧠 Sabse zaroori 5 lines (agar sirf 5 minute ho)

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
model = ModelName();  model.fit(X_train, y_train);  y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred);  OA = (cm[0, 0] + cm[1, 1]) / len(y_test) * 100
sc = StandardScaler();  X_train = sc.fit_transform(X_train);  X_test = sc.transform(X_test)
pca = PCA(n_components=2);  X_pca = pca.fit_transform(X_scaled);  print(pca.explained_variance_ratio_)
```

All the best! 🍀
