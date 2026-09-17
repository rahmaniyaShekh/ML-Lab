"""
Experiment 17: Write a program to preprocess a customer review text data followed by sentimental analysis.
"""

import os
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def clean_text(text):
    text = text.lower() # 1. Lowercasing
    text = re.sub(r'[^\w\s]', '', text) # 2. Punctuation removal
    text = re.sub(r'\d+', '', text) # 3. Number removal
    return text.strip()

def main():
    print("="*60)
    print("EXPERIMENT 17: TEXT PREPROCESSING & SENTIMENT ANALYSIS")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    print("\nOriginal Reviews Dataset:")
    print(df)

    # 1. Text Preprocessing
    df['Cleaned_Review'] = df['Review'].apply(clean_text)

    print("\n--- Preprocessed Text Samples ---")
    for idx, row in df.iterrows():
        print(f"[{row['Sentiment']:8s}] Raw: '{row['Review']}' => Cleaned: '{row['Cleaned_Review']}'")

    X_text = df['Cleaned_Review']
    y = df['Sentiment']

    # 2. Vectorization (TF-IDF)
    vectorizer = TfidfVectorizer()
    X_tfidf = vectorizer.fit_transform(X_text)

    print(f"\nTF-IDF Vocabulary Size: {len(vectorizer.get_feature_names_out())} unique words")

    # 3. Model Fitting
    model = LogisticRegression()
    model.fit(X_tfidf, y)

    y_pred = model.predict(X_tfidf)
    acc = accuracy_score(y, y_pred) * 100

    print(f"\nTraining Accuracy: {acc:.2f}%")

    # 4. Infer Sentiment on Unseen Customer Reviews
    new_reviews = [
        "Extremely satisfied! Outstanding design and superb quality.",
        "Worst item ever bought, complete rubbish and zero response from seller."
    ]

    cleaned_new = [clean_text(r) for r in new_reviews]
    tfidf_new = vectorizer.transform(cleaned_new)
    preds_new = model.predict(tfidf_new)

    print("\n--- New Customer Review Sentiment Inference ---")
    for review, pred in zip(new_reviews, preds_new):
        print(f"Review: '{review}' => Predicted Sentiment: [{pred}]")

    print("\nExperiment 17 executed successfully!")

if __name__ == "__main__":
    main()
