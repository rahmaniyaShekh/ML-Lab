"""
Experiment 17: Write a program to preprocess a customer review text data followed by sentimental analysis.
"""

import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    return text.strip()


def main():
    print("=" * 60)
    print("EXPERIMENT 17: TEXT PREPROCESSING & SENTIMENT ANALYSIS")
    print("=" * 60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    print("\nOriginal Reviews Dataset:")
    print(df)

    df["Cleaned_Review"] = df["Review"].apply(clean_text)

    print("\n--- Preprocessed Text Samples ---")
    for _, row in df.iterrows():
        print(
            f"[{row['Sentiment']:8s}] Raw: '{row['Review']}' => Cleaned: '{row['Cleaned_Review']}'"
        )

    X_text = df["Cleaned_Review"]
    y = df["Sentiment"]

    vectorizer = TfidfVectorizer()
    X_tfidf = vectorizer.fit_transform(X_text)
    print(f"\nTF-IDF Vocabulary Size: {len(vectorizer.get_feature_names_out())} unique words")

    model = LogisticRegression()
    model.fit(X_tfidf, y)

    y_pred = model.predict(X_tfidf)
    acc = accuracy_score(y, y_pred) * 100
    print(f"\nTraining Accuracy: {acc:.2f}%")

    new_reviews = [
        "Extremely satisfied! Outstanding design and superb quality.",
        "Worst item ever bought, complete rubbish and zero response from seller.",
    ]
    cleaned_new = [clean_text(r) for r in new_reviews]
    tfidf_new = vectorizer.transform(cleaned_new)
    preds_new = model.predict(tfidf_new)

    print("\n--- New Customer Review Sentiment Inference ---")
    for review, pred in zip(new_reviews, preds_new):
        print(f"Review: '{review}' => Predicted Sentiment: [{pred}]")

    # Plot TF-IDF Top Feature Importance
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]

    top_pos_idx = np.argsort(coefs)[-5:]
    top_neg_idx = np.argsort(coefs)[:5]
    top_indices = np.hstack([top_neg_idx, top_pos_idx])

    plt.figure(figsize=(8, 4))
    plt.barh(
        feature_names[top_indices],
        coefs[top_indices],
        color=["red" if c < 0 else "green" for c in coefs[top_indices]],
    )
    plt.xlabel("Logistic Regression Coefficient (Sentiment Weight)")
    plt.title("Top TF-IDF Words Influencing Sentiment Classification")
    plt.grid(True)

    plot_path = os.path.join(os.path.dirname(__file__), "tfidf_features_plot.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\nTF-IDF feature weights plot saved successfully to {plot_path}")

    print("\nExperiment 17 executed successfully!")


if __name__ == "__main__":
    main()
