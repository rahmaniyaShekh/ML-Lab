# Lab 17 — Customer Review Preprocessing + Sentiment Analysis

⬅️ [Lab 16](Lab-16_Ensemble-Bagging-Boosting.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 18](Lab-18_PCA-Large-Dataset.md) ➡️

> **Ek line me:** Customer reviews ka text saaf karo (lowercase, punctuation, numbers, spaces), use **TF-IDF** se numbers me badlo, Logistic Regression se Positive/Negative seekho, aur naye reviews ka sentiment batao.

| Dataset | Input | Output | Result (is code ka run) |
|---|---|---|---|
| 8 reviews (code me hi `pd.DataFrame`) | `Review` (text) | `Sentiment` (Positive / Negative) | Training acc 100 %; "Amazing quality, highly recommended!" → Positive; "Terrible product, complete waste of money." → Negative |

> **Source note:** Lab record PDF me nahi hai; repo ke `Experiment-17` ka logic hai (wahi 8 reviews). Wahan reviews `dataset.csv` se aate the → file ho toh `df = pd.read_csv("dataset.csv")` likho, baaki same.

## 1. Program kya karta hai aur kaise

1. **Data:** `pd.DataFrame({"Review": [...], "Sentiment": [...]})`.
2. **Preprocessing — `clean_text(text)`:**

| Step | Code | Example |
|---|---|---|
| lowercase | `text.lower()` | "Amazing!" → "amazing!" |
| punctuation hatao | `re.sub(r'[^\w\s]', '', text)` | "amazing!" → "amazing" |
| numbers hatao | `re.sub(r'\d+', '', text)` | "5 stars" → " stars" |
| extra spaces | `text.strip()` | " stars" → "stars" |

   Phir `df['Review'].apply(clean_text)` → har review pe lagao → `Cleaned_Review` column.
3. **Text → numbers (TF-IDF):** `vectorizer = TfidfVectorizer()` → `X = vectorizer.fit_transform(df['Cleaned_Review'])` → 8 × 57 matrix (57 unique words).
   - **TF** = word is review me kitni baar · **IDF** = word kitne kam reviews me (rare = important). "the", "is" jaise common words ka weight kam.
4. **Model:** `LogisticRegression()` → `fit(X, y)` → `accuracy_score(y, model.predict(X))` (training accuracy).
5. **Naye reviews:** `clean_text` → `vectorizer.transform(...)` (**fit nahi!**) → `model.predict` → Positive / Negative.

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `pd.DataFrame()` | Pandas | reviews + sentiment ka table (CSV na ho toh) | 3 |
| 2 | `re.sub()` | Python std-lib | `[^\w\s]` → punctuation hatao, `\d+` → numbers hatao | 1 |
| 3 | `.apply()` | Pandas | har review pe `clean_text` lagana | 1 |
| 4 | `TfidfVectorizer()` | scikit-learn | cleaned reviews → numeric matrix | 1 |
| 5 | `.fit_transform(X)` | scikit-learn | text → TF-IDF matrix | 7 |
| 6 | `LogisticRegression()` | scikit-learn | TF-IDF → Positive / Negative | 2 |
| 7 | `.fit(X, y)` | scikit-learn | TF-IDF features pe sentiment model | 9 |
| 8 | `accuracy_score()` | scikit-learn | training accuracy | 4 |
| 9 | `.predict(X)` | scikit-learn | training reviews + new reviews ka sentiment | 8 |
| 10 | `.transform(X)` | scikit-learn | new reviews → same vocabulary ka TF-IDF | 3 |

**Optional / skip kar sakte ho:**
- `X.shape` — TF-IDF matrix ka size dekhne ke liye

Core Python jo yahan zaroori hain (master table me nahi): `text.lower()`, `text.strip()`, `zip()`.

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| re (std-lib) | `import re` | regex se punctuation / numbers hatana |
| Pandas | `import pandas as pd` | reviews ka table + `apply` |
| scikit-learn | `from sklearn.feature_extraction.text import TfidfVectorizer`<br>`from sklearn.linear_model import LogisticRegression`<br>`from sklearn.metrics import accuracy_score` | text → numbers, model, accuracy |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> D["Data<br/>df = pd.DataFrame: Review (text), Sentiment<br/>8 reviews: 4 Positive, 4 Negative"]:::load
    D --> C1
    subgraph PRE["clean_text(text) - Preprocessing"]
        C1["text.lower()<br/>sab small letters"]:::prep --> C2["re.sub(r'[^\w\s]', khaali string, text)<br/>punctuation hatao"]:::prep
        C2 --> C3["re.sub(r'\d+', khaali string, text)<br/>numbers hatao"]:::prep
        C3 --> C4["text.strip()<br/>aage-peeche ke spaces hatao"]:::prep
    end
    C4 --> AP["df['Cleaned_Review'] = df['Review'].apply(clean_text)<br/>har review pe lagao"]:::prep
    AP --> TF["vectorizer = TfidfVectorizer()<br/>X = vectorizer.fit_transform(cleaned reviews)<br/>text to numbers : 8 x 57"]:::prep
    TF --> M["model = LogisticRegression()<br/>model.fit(X, y)"]:::model
    M --> ACC["accuracy_score(y, model.predict(X))<br/>training accuracy = 100 %"]:::eval
    M --> NW["New reviews<br/>clean_text, phir vectorizer.transform<br/>(fit nahi - same vocabulary)"]:::prep
    NW --> PR["model.predict(new_X)<br/>Positive / Negative print"]:::eval
    ACC --> E(["END"]):::io
    PR --> E
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **Regex decode:** `[^\w\s]` → `^` = NOT, `\w` = letter/digit, `\s` = space → "jo letter ya space nahi" = punctuation. `\d+` = ek ya zyada digits.
- Model **text nahi samajhta**, sirf numbers → isliye TF-IDF (ya CountVectorizer).
- **Naye data pe `transform`**, `fit_transform` nahi — warna vocabulary badal jayegi aur columns match nahi karenge (master sheet ka **Pattern 8** — scaling wala hi rule).
- Preprocessing order: **lower → punctuation → numbers → strip** (LPNS).
- Repo version me coefficients ka `barh` plot bhi tha (top words) — optional, isliye yahan skip.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Step 1: Customer review dataset (file ho toh: df = pd.read_csv("dataset.csv"))
df = pd.DataFrame({
    "Review": ["This product is absolutely amazing and works perfectly!",
               "Terrible experience, broke on the very first day. Waste of money.",
               "Super fast shipping, high quality build, highly recommended.",
               "Awful quality, disappointing performance and horrible customer service.",
               "Great value for money, exceeded my expectations completely!",
               "Defective product, unusable out of the box. Extremely unhappy.",
               "Fantastic build quality, smooth experience, love it!",
               "Poor quality materials, useless customer support, do not buy."],
    "Sentiment": ["Positive", "Negative", "Positive", "Negative",
                  "Positive", "Negative", "Positive", "Negative"]
})

# Step 2: Text Preprocessing
def clean_text(text):
    text = text.lower()                     # 1. lowercase
    text = re.sub(r'[^\w\s]', '', text)     # 2. punctuation hatao
    text = re.sub(r'\d+', '', text)         # 3. numbers hatao
    return text.strip()                     # 4. extra spaces hatao

df['Cleaned_Review'] = df['Review'].apply(clean_text)
print(df[['Review', 'Cleaned_Review']])

# Step 3: Text -> Numbers (TF-IDF)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['Cleaned_Review'])
y = df['Sentiment']
print("TF-IDF matrix shape:", X.shape)   # (reviews, unique words)

# Step 4: Sentiment model train
model = LogisticRegression()
model.fit(X, y)
print("Training Accuracy:", accuracy_score(y, model.predict(X)) * 100, "%")

# Step 5: New reviews ka sentiment predict karo
new_reviews = ["Amazing quality, highly recommended!",
               "Terrible product, complete waste of money."]
new_clean = [clean_text(r) for r in new_reviews]
new_X = vectorizer.transform(new_clean)
for review, pred in zip(new_reviews, model.predict(new_X)):
    print(review, "=>", pred)
```
</details>

---
⬅️ [Lab 16](Lab-16_Ensemble-Bagging-Boosting.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 18](Lab-18_PCA-Large-Dataset.md) ➡️
