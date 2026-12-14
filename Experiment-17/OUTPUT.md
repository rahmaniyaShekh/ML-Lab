# Execution Output - Experiment 17

## Environment & Run Details
- **Script Executed**: `experiment_17.py`
- **Working Directory**: `Experiment-17`
- **Python Version**: `3.13.2`

## Terminal Output (`stdout`)
```text
============================================================
EXPERIMENT 17: TEXT PREPROCESSING & SENTIMENT ANALYSIS
============================================================

Original Reviews Dataset:
                                              Review Sentiment
0  This product is absolutely amazing and works p...  Positive
1  Terrible experience, broke on the very first d...  Negative
2  Super fast shipping, high quality build, highl...  Positive
3  Awful quality, disappointing performance and h...  Negative
4  Great value for money, exceeded my expectation...  Positive
5  Defective product, unusable out of the box. Ex...  Negative
6  Fantastic build quality, smooth experience, lo...  Positive
7  Poor quality materials, useless customer suppo...  Negative

--- Preprocessed Text Samples ---
[Positive] Raw: 'This product is absolutely amazing and works perfectly!' => Cleaned: 'this product is absolutely amazing and works perfectly'
[Negative] Raw: 'Terrible experience, broke on the very first day. Waste of money.' => Cleaned: 'terrible experience broke on the very first day waste of money'
[Positive] Raw: 'Super fast shipping, high quality build, highly recommended.' => Cleaned: 'super fast shipping high quality build highly recommended'
[Negative] Raw: 'Awful quality, disappointing performance and horrible customer service.' => Cleaned: 'awful quality disappointing performance and horrible customer service'
[Positive] Raw: 'Great value for money, exceeded my expectations completely!' => Cleaned: 'great value for money exceeded my expectations completely'
[Negative] Raw: 'Defective product, unusable out of the box. Extremely unhappy.' => Cleaned: 'defective product unusable out of the box extremely unhappy'
[Positive] Raw: 'Fantastic build quality, smooth experience, love it!' => Cleaned: 'fantastic build quality smooth experience love it'
[Negative] Raw: 'Poor quality materials, useless customer support, do not buy.' => Cleaned: 'poor quality materials useless customer support do not buy'

TF-IDF Vocabulary Size: 57 unique words

Training Accuracy: 100.00%

--- New Customer Review Sentiment Inference ---
Review: 'Extremely satisfied! Outstanding design and superb quality.' => Predicted Sentiment: [Negative]
Review: 'Worst item ever bought, complete rubbish and zero response from seller.' => Predicted Sentiment: [Positive]

TF-IDF feature weights plot saved successfully to D:\vs code\Ml-Lab\Experiment-17\tfidf_features_plot.png

Experiment 17 executed successfully!
```
