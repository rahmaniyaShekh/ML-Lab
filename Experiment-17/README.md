# Experiment 17: Customer Review Text Preprocessing & Sentiment Analysis

## Objective
Preprocess raw text from customer product reviews (lowercasing, punctuation stripping, tokenization) and perform sentiment classification using Term Frequency-Inverse Document Frequency (TF-IDF) feature extraction.

## Mathematical Formulation

### 1. Term Frequency (TF)
$$ \text{TF}(t, d) = \frac{f_{t,d}}{\sum_{t' \in d} f_{t',d}} $$

### 2. Inverse Document Frequency (IDF)
$$ \text{IDF}(t, D) = \log\left( \frac{1 + |D|}{1 + |\{d \in D : t \in d\}|} \right) + 1 $$

### 3. TF-IDF Score
$$ \text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D) $$

## How to Run
```bash
python experiment_17.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![TF-IDF Sentiment Feature Weights](./tfidf_features_plot.png)
