# SMS Spam Filter

A text-message spam classifier that catches about 87% of spam while flagging only 3 of 904 real messages on a held-out test set. Includes a live demo.

**[Live demo](https://spam-filter-kc3k5rgcdbxzpxgbs4p7gd.streamlit.app/)**

![App screenshot](reports/figures/app_screenshot.png)

![Threshold slider demo](reports/figures/app_threshold_demo.png)
*Lowering the threshold to 0.61 flags a borderline message (62% spam probability) that the tuned default of 0.85 lets through.*

## Why this project
Spam filtering is a classic text classification problem; I wanted to understand the math behind Naive Bayes by building it myself, compare it with stronger models, and learn how to tune a model for a real tradeoff: blocking spam without blocking real messages.

## Data
UCI SMS Spam Collection: 5,574 labeled messages. I removed 403 exact duplicates before splitting, leaving 5,171 messages (12.6% spam), then made a stratified 80/20 train/test split (1,035 test messages: 904 ham, 131 spam). A unit test checks that train and test share no messages.

## Method
1. Removed duplicates and split the data before any modeling; the test set stayed untouched until the final evaluation
2. Implemented Naive Bayes from scratch (log probabilities, Laplace smoothing) and verified it against scikit-learn: identical predictions on all 1,035 test messages
3. Compared Naive Bayes, logistic regression, and a linear SVM with 5-fold cross-validation on the training set (TF-IDF features, unigrams and bigrams)
4. Found that logistic regression's low recall at default settings was a regularization effect: loosening it matched the SVM
5. Tuned regularization with grid search, then chose a decision threshold from cross-validated predictions to target 98% precision, because flagging a real message as spam is worse than missing one. I first tried 99%, but cross-validation showed it cost about 7 points of recall for about 1 point of precision

## Results

**Cross-validation (training set, 5-fold; spam is the positive class)**

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Naive Bayes (TF-IDF) | 1.000 | 0.682 | 0.810 |
| Logistic Regression (default) | 0.997 | 0.697 | 0.820 |
| Linear SVM | 0.982 | 0.904 | 0.941 |
| Logistic Regression (weaker regularization, C = 100) | 0.975 | 0.902 | 0.937 |

Default logistic regression looked weak only because its regularization was too strong for TF-IDF features. Loosening it closed the gap with the SVM.

**Final test set** (1,035 messages: 904 ham, 131 spam), tuned logistic regression (alpha = 0.001):

| Threshold | Precision | Recall | F1 | Real messages flagged | Spam missed |
|---|---|---|---|---|---|
| 0.5 (default) | 0.98 | 0.91 | 0.94 | 3 | 12 |
| 0.847 (98% precision target) | 0.97 | 0.87 | 0.92 | 3 | 17 |

The threshold was chosen from cross-validation on the training set, which predicted about 98% precision and 90% recall. The test set gave 97% and 87%, so the estimate held up. On this test set the stricter threshold flagged the same 3 real messages as the default but missed 5 more spam, so with only 131 spam messages the two settings are hard to tell apart statistically. I kept the threshold chosen before looking at test results.

Reference point: the from-scratch Naive Bayes with word counts scored 0.97 precision, 0.92 recall, and 0.95 F1 on the same test set. It was not used for model selection, and the gap to logistic regression is within noise.

![Confusion matrix](reports/figures/confusion_matrix.png)
![Precision-recall curve](reports/figures/pr_curve.png)

## Error analysis
Of the 17 missed spam messages, 11 received a spam probability below 5%, so the model was confidently wrong; lowering the threshold to 0.5 recovers at most 5 of them. They fall into a few groups: adult or dating spam written in a casual texting style, promotions and quiz-style messages with no typical spam vocabulary, and very short messages that are little more than a phone number. Phone numbers are one-off tokens the model cannot learn from, and a few errors are near-duplicates of each other. One of the 3 false positives is an automated free-SMS advertisement, which is arguably spam itself, so some errors may be label noise. Full breakdown: `notebooks/03_error_analysis.ipynb`.

## Limitations
- Small, dated dataset; spammers change their wording over time
- Trained on SMS only, so it will not transfer cleanly to email
- The test set has only 131 spam messages, so differences of a point or two between models are within noise (one message is about 0.8 points of recall)
- Exact duplicates were removed, but near-copies remain and can make scores slightly optimistic
- The dataset mixes message sources, so the model may partly learn source-specific vocabulary instead of general spam patterns
- The threshold was tuned for this dataset's spam rate (about 13%); real traffic with a different spam rate would shift precision

## Run it yourself
```bash
git clone https://github.com/addiegregory/spam-filter.git
cd spam-filter
pip install -r requirements-dev.txt
python -m pytest
python -m src.train
streamlit run app.py
```

## Project structure
```
spam-filter/
├── app.py
├── requirements.txt
├── requirements-dev.txt
├── data/SMSSpamCollection
├── notebooks/        01_eda, 02_models, 03_error_analysis
├── src/              data.py, naive_bayes.py, train.py
├── tests/            test_data.py, test_naive_bayes.py
├── models/           model.joblib, metrics.json
└── reports/          model_comparison.csv, figures/
```

## Credits
Dataset: UCI Machine Learning Repository, SMS Spam Collection (Almeida, Gomez Hidalgo, and Yamakami, 2011). Check the dataset page for the exact citation and license terms.
