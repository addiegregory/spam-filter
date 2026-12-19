# SMS Spam Filter

[![Tests](https://github.com/addiegregory/spam-filter/actions/workflows/tests.yml/badge.svg)](https://github.com/addiegregory/spam-filter/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-Streamlit-ff4b4b)](https://spam-filter-kc3k5rgcdbxzpxgbs4p7gd.streamlit.app/)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

A text-message spam classifier that catches about 95% of spam while flagging only 4 of 904 real messages on a held-out test set, split so that no test message has a near-copy in the training data. Includes a live demo and a REST API.

**[Try the live demo](https://spam-filter-kc3k5rgcdbxzpxgbs4p7gd.streamlit.app/)**

## Highlights

- **Naive Bayes from scratch**, checked against scikit-learn: identical predictions on all 1,035 test messages.
- **Error analysis that changed the model.** Reading v1's misses led to character n-grams, which cut missed spam in cross-validation from 53 to 23 of 522.
- **A threshold chosen for the cost of mistakes.** It targets 98% precision, because losing a real message is worse than seeing a spam one.
- **Data leaks found and fixed (v3).** A placeholder that appeared only in real messages leaked the label, and 98 spam messages were near-copies of shared templates. v3 removes the placeholder and splits by template, so the scores are harder to inflate.
- **Tested and deployed.** CI checks for train/test leakage (including near-duplicates), checks that the saved model still reproduces the metrics below, and runs the app end to end.
- **Simple model, checked against heavier ones.** A sentence-embedding blend and a fine-tuned DistilBERT were tested against v3; neither gained enough to justify 100 to 300 times the model size, so v3 stays.

![App screenshot](reports/figures/app_screenshot.png)

![Threshold slider demo](reports/figures/app_threshold_demo.png)
*Lowering the threshold to 0.39 flags a borderline message (40% spam probability) that the tuned default of 0.43 lets through.*

## Why this project
Spam filtering is a classic text classification problem; I wanted to understand the math behind Naive Bayes by building it myself, compare it with stronger models, and learn how to tune a model for a real tradeoff: blocking spam without blocking real messages.

## Data
UCI SMS Spam Collection: 5,574 labeled messages. I decode HTML entities and replace the dataset's anonymized-number placeholder, which appeared only in real messages and so leaked the label. I removed 403 exact duplicates, leaving 5,171 messages (12.6% spam), then made a stratified 80/20 split that keeps near-duplicates (messages identical after ignoring case, digits, and punctuation) on the same side: 1,035 test messages, 904 ham and 131 spam. Unit tests check that train and test share no messages and no near-duplicate groups.

## Method
1. Removed duplicates and split the data before any modeling
2. Implemented Naive Bayes from scratch (log probabilities, Laplace smoothing) and verified it against scikit-learn: identical predictions on all 1,035 test messages
3. Compared Naive Bayes, logistic regression, and a linear SVM with 5-fold cross-validation on the training set (word TF-IDF, unigrams and bigrams)
4. Found that logistic regression's low recall at default settings was a regularization effect: loosening it matched the SVM
5. Ran an error analysis on the first model (v1), then tested four feature variants with cross-validation and added character n-grams (v2)
6. Tuned regularization with grid search, then chose a decision threshold from cross-validated predictions targeting 98% precision, because flagging a real message as spam is worse than missing one. Both versions use the same target, so they compare like-for-like
7. Fixed two data issues found along the way (v3): the label-leaking placeholder, and spam templates whose near-copies could land in both train and test. Cross-validation folds are grouped the same way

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

### Sentence embeddings (cross-validation, training set)

I also tested a pretrained sentence encoder (all-MiniLM-L6-v2) with logistic regression (`notebooks/05_embeddings.ipynb`). Its best recall at 98% precision was 0.910: about the same as words-only features (0.898) and well below v2 (0.956). The encoder captures general meaning but blurs the surface signals that mark SMS spam, such as premium-rate numbers, prices, URLs, and misspellings, so I kept v2.
Averaging the embedding model with v2 raised cross-validated recall at 98% precision from 0.956 to 0.969 (about 7 more spam messages out of 522), partly by catching casual-style spam that v2 misses. I re-checked the blend on the v3 pipeline in `notebooks/07_blend.ipynb`: the gain held (0.950 to 0.964, 7 more spam out of 522) but stayed below the 0.02 bar I set before running, and the blend would add 763 MB of packages, a 92 MB model, and about 21 ms per message. I kept v3.

### Data quality fixes (v3, cross-validation, training set)

All 309 messages containing HTML entities are real (ham) messages, because the dataset stored its anonymized-number placeholder as `&lt;#&gt;`, so the model could learn "placeholder means ham". Separately, 58 groups of messages are near-copies of each other, including 98 of the 653 spam messages, and a random split can put copies of the same template in both train and test. Effect of each fix with the v2 model:

| Data | Split | Recall at 98% precision | Spam missed (of 522) |
|---|---|---|---|
| As distributed (v2) | random | 0.956 | 23 |
| As distributed | grouped by template | 0.946 | 28 |
| Cleaned | random | 0.950 | 26 |
| **Cleaned (v3)** | **grouped by template** | **0.950** | **26** |

Both fixes lowered the estimate slightly, the expected direction: the placeholder and the template copies made the task look easier than it is. The changes are a few messages, within noise, so the gain is a more trustworthy estimate rather than a better model. Each row uses the training set of its own split.

### Final test set (v3)

1,035 messages (904 ham, 131 spam), split by template group. Tuned logistic regression (alpha = 0.001) on words and character n-grams.

| Threshold | Precision | Recall | F1 | Real messages flagged | Spam missed |
|---|---|---|---|---|---|
| **0.434 (98% precision target)** | **0.97** | **0.95** | **0.96** | **4** | **6** |
| 0.5 (default) | 0.98 | 0.95 | 0.97 | 3 | 6 |

- **The threshold estimate held up.** Cross-validation predicted about 98% precision and 95% recall at the chosen threshold; the test set gave 97% and 95%.
- **On this test set the default cutoff happens to be one false positive better.** That is within noise, and I kept the threshold chosen before seeing the test results.
- **This test set differs from the one used for v1 and v2**, because the split changed, so the tables are not directly comparable. The v3 numbers are the more trustworthy estimate, since no test message has a near-copy in training.

### Earlier versions (v1 and v2, original split)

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

### Domain shift: SMS to email (`notebooks/06_domain_shift.ipynb`)

I trained a second model the same way on the Enron-Spam email corpus and scored each model on both test sets (SMS: 1,035 messages, 131 spam; email: 6,090 emails, 2,908 spam).

| Trained on | Tested on | Precision | Recall | Average precision |
|---|---|---|---|---|
| SMS | SMS | 0.969 | 0.954 | 0.980 |
| SMS | email | 0.478 | 0.637 | 0.581 |
| email | SMS | 0.144 | 0.924 | 0.168 |
| email | email | 0.976 | 0.995 | 0.999 |

Neither model transfers: the SMS model's precision on email equals the share of spam in that test set, so it does no better than guessing, and the email model flags 722 of 904 real text messages. It is not a threshold problem; the SMS model gives real and spam emails nearly the same scores. The email model's near-perfect in-domain score is also partly a shortcut: its top features include years and Enron names, because the corpus combines Enron employees' real mail with spam collected separately. Lesson: a spam filter needs training data from the channel and people it will serve.

### Fine-tuned DistilBERT (`notebooks/08_distilbert.ipynb`)

I fine-tuned `distilbert-base-uncased` on the v3 training data, using a 10% validation split (by template group) to pick the epoch and the threshold, and compared it with v3 on the same test set.

| Model | Precision | Recall | Average precision | Model size | CPU time per message |
|---|---|---|---|---|---|
| **v3** | **0.969** | **0.954** | **0.980** | **0.9 MB** | **2.4 ms** |
| DistilBERT | 1.000 | 0.786 | 0.987 | 269 MB | 22.4 ms |

DistilBERT ranks messages about as well as v3, but its threshold, estimated from only 52 validation spam messages, was so strict that it missed 28 spam messages to v3's 6. At 300 times the size and 10 times the CPU time per message, it is not worth shipping here: a well-tuned linear model matches a transformer on this task.

## Error analysis
The 6 spam messages v3 misses read like normal messages: two jokes sent by a joke-of-the-day service, a promotion, a trivia quiz, a casual flirty message, and one that reads like a person asking about a prize. Five of them score below 1% spam probability, so better features, not a different threshold, would be needed to catch them. Of the 4 false positives, one is an automated free-SMS advertisement that is arguably spam itself; the other three are short personal messages containing words like *text* and *stop*, which are strong spam signals elsewhere. The full breakdown is in `notebooks/03_error_analysis.ipynb`; earlier analyses are preserved under the `v1.0` and `v2.2` tags.

## Limitations
- Small, dated dataset. Modern bank and parcel phishing texts score near zero, because the dataset predates that style of scam
- Trained on SMS only. On email, it does no better than guessing (measured in `notebooks/06_domain_shift.ipynb`)
- The test set has only 131 spam messages, so differences of a point or two are within noise (one message is about 0.8 points of recall)
- Near-duplicates are grouped only when they match exactly after ignoring case, digits, and punctuation; template variants with extra or different wording can still land on both sides of the split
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

Notebooks 05, 07, and 08 need `python -m pip install sentence-transformers`, which installs PyTorch, and download pretrained models on first run. Notebook 06 downloads the Enron-Spam email data.

## API

The model is also served as a small REST API built with FastAPI (`src/api.py`), with input validation and automated tests.

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn src.api:app
```

Then open http://127.0.0.1:8000/docs for an interactive page where you can send test messages.

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Returns `{"status": "ok"}` |
| `/predict` | POST | Takes `{"text": "..."}` (1 to 2,000 characters) and returns the spam probability, the verdict, and the threshold used. Empty text returns a 422 error |

Example request body:

```json
{"text": "WINNER! Claim your free prize now, call 09061234567"}
```

Response:

```json
{"spam_probability": 0.9999995674661767, "is_spam": true, "threshold": 0.43392333058653987}
```

### Run with Docker

```bash
docker build -t spam-filter-api .
docker run -p 8000:8000 spam-filter-api
```

Then open http://localhost:8000/docs.

## Project structure

```
spam-filter/
├── app.py                Streamlit demo
├── Dockerfile            container for the API
├── requirements.txt
├── requirements-api.txt
├── requirements-dev.txt
├── data/SMSSpamCollection
├── notebooks/            01_eda, 02_models, 03_error_analysis, 04_feature_experiments, 05_embeddings, 06_domain_shift, 07_blend, 08_distilbert
├── src/                  api.py, data.py, naive_bayes.py, train.py
├── tests/                test_api.py, test_app.py, test_data.py, test_model.py, test_naive_bayes.py
├── models/               model.joblib, metrics.json
└── reports/              model_comparison.csv, figures/
```

## Credits
Dataset: [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), UCI Machine Learning Repository, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Introduced in T. A. Almeida, J. M. Gómez Hidalgo, and A. Yamakami, "Contributions to the Study of SMS Spam Filtering: New Collection and Results," ACM Symposium on Document Engineering, 2011.

Email data for notebook 06: the Enron-Spam corpus (V. Metsis, I. Androutsopoulos, and G. Paliouras, "Spam Filtering with Naive Bayes - Which Naive Bayes?", CEAS 2006), downloaded at run time from [MWiechmann/enron_spam_data](https://github.com/MWiechmann/enron_spam_data) and not stored in this repo.