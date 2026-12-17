# SMS Spam Filter

A text-message spam classifier that catches about 94% of spam while flagging only 3 of 904 real messages on a held-out test set. Includes a live demo with an adjustable decision threshold and a per-word explanation of each verdict.

**[Live demo](https://spam-filter-kc3k5rgcdbxzpxgbs4p7gd.streamlit.app/)**

![App screenshot](reports/figures/app_screenshot.png)

![Threshold slider demo](reports/figures/app_threshold_demo.png)
*Lowering the threshold to 0.44 flags a borderline message (46% spam probability) that the tuned default of 0.56 lets through.*

## Why this project
Spam filtering is a classic text classification problem; I wanted to understand the math behind Naive Bayes by building it myself, compare it with stronger models, and learn how to tune a model for a real tradeoff: blocking spam without blocking real messages.

## Data
UCI SMS Spam Collection: 5,574 labeled messages. I removed 403 exact duplicates before splitting, leaving 5,171 messages (12.6% spam), then made a stratified 80/20 train/test split (1,035 test messages: 904 ham, 131 spam). A unit test checks that train and test share no messages.

## Method
1. Removed duplicates and split the data before any modeling
2. Implemented Naive Bayes from scratch (log probabilities, Laplace smoothing) and verified it against scikit-learn: identical predictions on all 1,035 test messages
3. Compared Naive Bayes, logistic regression, and a linear SVM with 5-fold cross-validation on the training set (word TF-IDF, unigrams and bigrams)
4. Found that logistic regression's low recall at default settings was a regularization effect: loosening it matched the SVM
5. Ran an error analysis on the first model (v1), then tested four feature variants with cross-validation and added character n-grams (v2)
6. Tuned regularization with grid search, then chose a decision threshold from cross-validated predictions targeting 98% precision, because flagging a real message as spam is worse than missing one. Both versions use the same target, so they compare like-for-like

## Results

### Model comparison (cross-validation, training set)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Naive Bayes (TF-IDF) | 1.000 | 0.682 | 0.810 |
| Logistic Regression (default) | 0.997 | 0.697 | 0.820 |
| Linear SVM | 0.982 | 0.904 | 0.941 |
| Logistic Regression (weaker regularization, C = 100) | 0.975 | 0.902 | 0.937 |

Default logistic regression looked weak only because its regularization was too strong for TF-IDF features. Loosening it closed the gap with the SVM, and I kept logistic regression because it outputs probabilities, which threshold tuning needs.

### Feature experiments (cross-validation, training set)

The v1 error analysis showed misspellings, garbled web addresses, and one-off phone numbers defeating word features, so I tested four variants (`notebooks/04_feature_experiments.ipynb`):

| Variant | F1 at 0.5 | Recall at 98% precision | Spam missed (of 522) |
|---|---|---|---|
| Baseline (words only) | 0.944 | 0.898 | 53 |
| + normalize numbers and URLs | 0.948 | 0.908 | 48 |
| + character n-grams | 0.966 | 0.956 | 23 |
| + hand-built features | 0.952 | 0.914 | 45 |
| All three combined | 0.961 | 0.943 | 30 |

Character n-grams won clearly, cutting missed training spam from 53 to 23. Combining every variant did worse than character n-grams alone, likely because normalization strips the raw digits and URLs that the character n-grams learn from.

### Final test set

1,035 messages (904 ham, 131 spam). Both versions use tuned logistic regression (alpha = 0.001).

| Version | Threshold | Precision | Recall | F1 | Real messages flagged | Spam missed |
|---|---|---|---|---|---|---|
| v1: words only | 0.847 | 0.97 | 0.87 | 0.92 | 3 | 17 |
| **v2: words + character n-grams** | **0.564** | **0.98** | **0.94** | **0.96** | **3** | **8** |
| v2 at the default cutoff | 0.5 | 0.98 | 0.95 | 0.96 | 3 | 7 |

- **v2 fixed 9 of v1's 17 misses and introduced no new ones**, with no increase in false positives.
- **The threshold estimate held up.** Cross-validation on the training set predicted about 98% precision and 96% recall for v2, and the test set gave 98% and 94%.
- **The threshold barely matters for v2.** The default 0.5 cutoff catches one more spam message, which is within noise for 131 spam messages.
- **Caveat:** the character n-gram idea came from reading v1's test-set errors, so the cross-validation results above are the real evidence for the change. The v2 test numbers are a check on it, not an unbiased estimate of an untouched model.

Reference point: the from-scratch Naive Bayes with word counts scored 0.97 precision, 0.92 recall, and 0.95 F1 on the same test set. It was not used for model selection.

![Confusion matrix](reports/figures/confusion_matrix.png)
![Precision-recall curve](reports/figures/pr_curve.png)

## Error analysis
The 8 spam messages v2 still misses read like normal conversation or contain no spam vocabulary: adult or dating spam in a casual texting style, a promotion, a trivia quiz, a joke, a very short message, and one borderline missed-call alert. Four of them score below 5% spam probability, so better features, not a different threshold, would be needed to catch them. Of the 3 false positives, one is an automated free-SMS advertisement that is arguably spam itself. The full breakdown is in `notebooks/03_error_analysis.ipynb`; the v1 analysis is preserved under the `v1.0` tag.

## Limitations
- Small, dated dataset. Modern bank and parcel phishing texts score near zero, because the dataset predates that style of scam
- Trained on SMS only, so it will not transfer cleanly to email
- The test set has only 131 spam messages, so differences of a point or two are within noise (one message is about 0.8 points of recall)
- Exact duplicates were removed, but near-copies remain and can make scores slightly optimistic
- The dataset mixes message sources, so the model may partly learn source-specific vocabulary instead of general spam patterns
- The threshold was tuned for this dataset's spam rate (about 13%); real traffic with a different spam rate would shift precision

## Run it yourself
Requires Python 3.12 or newer.

```bash
git clone https://github.com/addiegregory/spam-filter.git
cd spam-filter
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
python -m pip install -r requirements-dev.txt
python -m pytest                  # run the tests
python -m streamlit run app.py    # open the demo at http://localhost:8501
```

The trained model is included in `models/`, so the app runs without training first. To retrain from scratch (this overwrites `models/model.joblib` and `models/metrics.json`):

```bash
python -m src.train
```

## Project structure

```
spam-filter/
├── app.py                Streamlit demo
├── requirements.txt
├── requirements-dev.txt
├── data/SMSSpamCollection
├── notebooks/            01_eda, 02_models, 03_error_analysis, 04_feature_experiments
├── src/                  data.py, naive_bayes.py, train.py
├── tests/                test_data.py, test_naive_bayes.py
├── models/               model.joblib, metrics.json
└── reports/              model_comparison.csv, figures/
```

## Credits
Dataset: UCI Machine Learning Repository, SMS Spam Collection (Almeida, Gomez Hidalgo, and Yamakami, 2011). Check the dataset page for the exact citation and license terms.
