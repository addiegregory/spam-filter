# Experiment log

Every model change and experiment in this project, in the order it happened, with the evidence behind each decision. The [README](../README.md) has the summary; this page has the full numbers. Each section names the notebook that produced it.

**Evaluation rules used throughout**
- Model choices are made with 5-fold cross-validation on the training set; the test set is used once per version, for the final report.
- The main metric is **recall at 98% precision**: how much spam the model catches while flagging at most about 1 real message for every 50 it flags. Losing a real message costs more than seeing a spam one.
- From v3 on, cross-validation folds and the train/test split keep near-duplicate messages together (see [v3](#v3-data-quality-fixes)).
- The test set has 131 spam messages, so one message is about 0.8 points of recall; differences of a point or two are within noise.

## Contents
1. [Baseline model comparison (v1)](#v1-baseline-model-comparison)
2. [Feature experiments (v2)](#v2-feature-experiments)
3. [Sentence embeddings](#sentence-embeddings)
4. [Data quality fixes (v3)](#v3-data-quality-fixes)
5. [Test-set results by version](#test-set-results-by-version)
6. [Error analysis (v3)](#error-analysis-v3)
7. [Domain shift: SMS to email](#domain-shift-sms-to-email)
8. [Fine-tuned DistilBERT](#fine-tuned-distilbert)

## v1: Baseline model comparison

Notebook: [`02_models.ipynb`](../notebooks/02_models.ipynb). Word TF-IDF features (unigrams and bigrams), v2 data pipeline.

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Naive Bayes (TF-IDF) | 1.000 | 0.682 | 0.810 |
| Logistic Regression (default) | 0.997 | 0.697 | 0.820 |
| Linear SVM | 0.982 | 0.904 | 0.941 |
| Logistic Regression (weaker regularization, C = 100) | 0.975 | 0.902 | 0.937 |

Default logistic regression looked weak only because its regularization was too strong for TF-IDF features. Loosening it closed the gap with the SVM, and I kept logistic regression because it outputs probabilities, which threshold tuning needs.

I also implemented Naive Bayes from scratch ([`src/naive_bayes.py`](../src/naive_bayes.py)) and checked it against scikit-learn's `MultinomialNB` with the same tokenization and smoothing: the two made identical predictions on all 1,035 test messages. On word counts it scored 0.97 precision, 0.92 recall, and 0.95 F1 on the test set; it was a correctness check and was not used for model selection.

## v2: Feature experiments

Notebooks: [`03_error_analysis.ipynb`](../notebooks/03_error_analysis.ipynb) (v1's errors, preserved under the `v1.0` tag) and [`04_feature_experiments.ipynb`](../notebooks/04_feature_experiments.ipynb).

The v1 error analysis showed misspellings, garbled web addresses, and one-off phone numbers defeating word features, so I tested four variants (`notebooks/04_feature_experiments.ipynb`):

| Variant | F1 at 0.5 | Recall at 98% precision | Spam missed (of 522) |
|---|---|---|---|
| Baseline (words only) | 0.944 | 0.898 | 53 |
| + normalize numbers and URLs | 0.948 | 0.908 | 48 |
| + character n-grams | 0.966 | 0.956 | 23 |
| + hand-built features | 0.952 | 0.914 | 45 |
| All three combined | 0.961 | 0.943 | 30 |

Character n-grams won clearly, cutting missed training spam from 53 to 23. Combining every variant did worse than character n-grams alone, likely because normalization strips the raw digits and URLs that the character n-grams learn from.

## Sentence embeddings

Notebooks: [`05_embeddings.ipynb`](../notebooks/05_embeddings.ipynb) (v2 pipeline) and [`07_blend.ipynb`](../notebooks/07_blend.ipynb) (v3 pipeline, with a decision rule set before running).

I also tested a pretrained sentence encoder (all-MiniLM-L6-v2) with logistic regression (`notebooks/05_embeddings.ipynb`). Its best recall at 98% precision was 0.910: about the same as words-only features (0.898) and well below v2 (0.956). The encoder captures general meaning but blurs the surface signals that mark SMS spam, such as premium-rate numbers, prices, URLs, and misspellings, so I kept v2.
Averaging the embedding model with v2 raised cross-validated recall at 98% precision from 0.956 to 0.969 (about 7 more spam messages out of 522), partly by catching casual-style spam that v2 misses. I re-checked the blend on the v3 pipeline in `notebooks/07_blend.ipynb`: the gain held (0.950 to 0.964, 7 more spam out of 522) but stayed below the 0.02 bar I set before running, and the blend would add 763 MB of packages, a 92 MB model, and about 21 ms per message. I kept v3.

Blend re-check on the v3 pipeline (grouped cross-validation, 522 training spam messages):

| Model | Recall at 98% precision | Spam missed |
|---|---|---|
| v3 (words + characters) | 0.950 | 26 |
| Embeddings, C = 1 | 0.847 | 80 |
| Embeddings, C = 10 | 0.921 | 41 |
| Embeddings, C = 100 | 0.906 | 49 |
| Blend: average of v3 and embeddings (C = 10) | 0.964 | 19 |

| Deployment cost | v3 | Blend adds |
|---|---|---|
| Python packages | 237 MB | 763 MB |
| Model files | 0.9 MB | 91.6 MB |
| CPU time per message | 2.4 ms | 21.2 ms |

Decision rule, set before running: adopt only if the blend gains at least 0.02. It gained 0.014, so v3 stays.

## v3: Data quality fixes

Notebooks: [`01_eda.ipynb`](../notebooks/01_eda.ipynb) (the placeholder finding) and [`src/data.py`](../src/data.py) (cleaning and grouped split).

All 309 messages containing HTML entities are real (ham) messages, because the dataset stored its anonymized-number placeholder as `&lt;#&gt;`, so the model could learn "placeholder means ham". Separately, 58 groups of messages are near-copies of each other, including 98 of the 653 spam messages, and a random split can put copies of the same template in both train and test. Effect of each fix with the v2 model:

| Data | Split | Recall at 98% precision | Spam missed (of 522) |
|---|---|---|---|
| As distributed (v2) | random | 0.956 | 23 |
| As distributed | grouped by template | 0.946 | 28 |
| Cleaned | random | 0.950 | 26 |
| **Cleaned (v3)** | **grouped by template** | **0.950** | **26** |

Both fixes lowered the estimate slightly, the expected direction: the placeholder and the template copies made the task look easier than it is. The changes are a few messages, within noise, so the gain is a more trustworthy estimate rather than a better model. Each row uses the training set of its own split.

## Test-set results by version

### v3 (current)

1,035 messages (904 ham, 131 spam), split by template group. Tuned logistic regression (alpha = 0.001) on words and character n-grams.

| Threshold | Precision | Recall | F1 | Real messages flagged | Spam missed |
|---|---|---|---|---|---|
| **0.434 (98% precision target)** | **0.97** | **0.95** | **0.96** | **4** | **6** |
| 0.5 (default) | 0.98 | 0.95 | 0.97 | 3 | 6 |

- **The threshold estimate held up.** Cross-validation predicted about 98% precision and 95% recall at the chosen threshold; the test set gave 97% and 95%.
- **On this test set the default cutoff happens to be one false positive better.** That is within noise, and I kept the threshold chosen before seeing the test results.
- **This test set differs from the one used for v1 and v2**, because the split changed, so the tables are not directly comparable. The v3 numbers are the more trustworthy estimate, since no test message has a near-copy in training.

### v1 and v2 (original split)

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

## Error analysis (v3)

Notebook: [`03_error_analysis.ipynb`](../notebooks/03_error_analysis.ipynb).

The 6 spam messages v3 misses read like normal messages: two jokes sent by a joke-of-the-day service, a promotion, a trivia quiz, a casual flirty message, and one that reads like a person asking about a prize. Five of them score below 1% spam probability, so better features, not a different threshold, would be needed to catch them. Of the 4 false positives, one is an automated free-SMS advertisement that is arguably spam itself; the other three are short personal messages containing words like *text* and *stop*, which are strong spam signals elsewhere. Earlier analyses are preserved under the `v1.0` and `v2.2` tags.

## Domain shift: SMS to email

Notebook: [`06_domain_shift.ipynb`](../notebooks/06_domain_shift.ipynb).

I trained a second model the same way on the Enron-Spam email corpus and scored each model on both test sets (SMS: 1,035 messages, 131 spam; email: 6,090 emails, 2,908 spam).

| Trained on | Tested on | Precision | Recall | Average precision |
|---|---|---|---|---|
| SMS | SMS | 0.969 | 0.954 | 0.980 |
| SMS | email | 0.478 | 0.637 | 0.581 |
| email | SMS | 0.144 | 0.924 | 0.168 |
| email | email | 0.976 | 0.995 | 0.999 |

Neither model transfers: the SMS model's precision on email equals the share of spam in that test set, so it does no better than guessing, and the email model flags 722 of 904 real text messages. It is not a threshold problem; the SMS model gives real and spam emails nearly the same scores. The email model's near-perfect in-domain score is also partly a shortcut: its top features include years and Enron names, because the corpus combines Enron employees' real mail with spam collected separately. Lesson: a spam filter needs training data from the channel and people it will serve.

## Fine-tuned DistilBERT

Notebook: [`08_distilbert.ipynb`](../notebooks/08_distilbert.ipynb).

I fine-tuned `distilbert-base-uncased` on the v3 training data, using a 10% validation split (by template group) to pick the epoch and the threshold, and compared it with v3 on the same test set.

| Model | Precision | Recall | Average precision | Model size | CPU time per message |
|---|---|---|---|---|---|
| **v3** | **0.969** | **0.954** | **0.980** | **0.9 MB** | **2.4 ms** |
| DistilBERT | 1.000 | 0.786 | 0.987 | 269 MB | 22.4 ms |

DistilBERT ranks messages about as well as v3, but its threshold, estimated from only 52 validation spam messages, was so strict that it missed 28 spam messages to v3's 6. At 300 times the size and 10 times the CPU time per message, it is not worth shipping here: a well-tuned linear model matches a transformer on this task.
