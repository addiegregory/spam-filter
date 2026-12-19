# Model card: SMS spam filter (v3)

This card follows the structure proposed in *Model Cards for Model Reporting* (Mitchell et al., 2019). Full experiment details are in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Model details

| | |
|---|---|
| Developer | [@addiegregory](https://github.com/addiegregory) |
| Version | v3 model, first released in `v3.0` (December 2026) |
| Type | Binary text classifier (spam vs. not spam) |
| Features | TF-IDF on word unigrams and bigrams (min. 2 documents) plus character 2- to 5-grams within word boundaries (min. 3 documents) |
| Classifier | Logistic regression, regularization alpha = 0.001, tuned by grouped 5-fold cross-validation |
| Decision threshold | 0.434: the lowest threshold whose cross-validated precision reaches 98% |
| Size and speed | 0.9 MB on disk; about 2.4 ms per message on a laptop CPU |
| Framework | scikit-learn 1.10.0 |
| Code | [`src/train.py`](src/train.py) trains it; [`src/predict.py`](src/predict.py) serves it |
| License | MIT (code); the training data is CC BY 4.0 |

## Intended use

- **Primary use:** a portfolio and teaching project showing how to build, evaluate, and serve a text classifier with honest evaluation.
- **Supported task:** scoring short English text messages (SMS) for spam, with a person reviewing anything flagged.
- **Out of scope:**
  - **Email.** On the Enron-Spam corpus the model does no better than guessing (precision 0.478, equal to the share of spam).
  - **Modern phishing**, such as fake bank, parcel, or refund texts. The training data dates from around 2011 and predates these scams; test messages of this kind score near zero.
  - **Languages other than English.**
  - **Automatic deletion** of messages without review, or any security-critical filtering.

## Factors

- **Channel:** trained and evaluated only on SMS. Message length and vocabulary differ sharply between SMS and email.
- **Dialect and source:** per the dataset description, all 425 spam messages from its largest spam source come from a UK complaint forum, while 3,375 of the 4,827 real messages come from a corpus of messages mostly from Singaporean university students. The model's strongest features reflect this: *uk* points toward spam, and Singaporean English particles such as *lor* and *da* point toward real. Performance on other dialects has not been measured.
- **Spam rate:** the threshold was tuned where about 13% of messages are spam. At a different spam rate, the same threshold gives a different precision.

## Metrics

- **Primary:** recall at a fixed precision target of 98%. Flagging a real message (a false positive) costs the user more than seeing one spam message, so the threshold is set for precision first.
- **Also reported:** precision, recall, and F1 at the chosen threshold; average precision, which does not depend on the threshold; and counts of real messages flagged and spam missed.
- **Uncertainty:** the test set holds 131 spam messages, so one message moves recall by about 0.8 points. The intervals below are 95% Wilson score intervals.

## Training and evaluation data

- **Source:** [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida, Gómez Hidalgo, and Yamakami, 2011): 5,574 labeled English messages.
- **Preprocessing:** HTML entities are decoded, and the anonymized-number placeholder `&lt;#&gt;`, which appeared only in real messages and leaked the label, is replaced with a digit. Exact duplicates are removed, leaving 5,171 messages (12.6% spam).
- **Split:** a stratified 80/20 split that keeps near-duplicates (messages identical after ignoring case, digits, and punctuation) on the same side. Training: 4,136 messages. Test: 1,035 messages (904 real, 131 spam), used once for the final report.

## Quantitative analysis

Held-out test set, at the 0.434 threshold:

| Metric | Value | 95% interval |
|---|---|---|
| Precision | 0.969 (125 of 129 flagged messages were spam) | 0.923 to 0.988 |
| Recall | 0.954 (125 of 131 spam messages caught) | 0.904 to 0.979 |
| False positive rate | 0.44% (4 of 904 real messages flagged) | 0.2% to 1.1% |
| F1 | 0.962 | |
| Average precision | 0.980 | |

Cross-validation on the training set predicted about 98% precision and 95% recall at this threshold, close to the test result.

Comparison with heavier models (details in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)):

| Model | Result | Cost | Decision |
|---|---|---|---|
| Blend with sentence embeddings | +0.014 recall at 98% precision in cross-validation | +763 MB of packages, about 10 times slower | Not adopted (pre-set bar: +0.02) |
| Fine-tuned DistilBERT | Average precision 0.987 vs. 0.980; recall 0.786 at its validation-chosen threshold | 269 MB, about 10 times slower | Not adopted |

## Ethical considerations

- **Hidden real messages are the main harm.** A false positive can hide something important, which is why the threshold favors precision. Anything flagged should go to a spam folder a person can check, not be deleted.
- **Dialect bias.** Because most real messages come from one community and most spam from another, the model partly associates dialect with legitimacy. Messages written in other varieties of English could be misjudged more often; this has not been measured.
- **Privacy.** The training data is a public research corpus of messages from volunteers and public sources. No user data is collected by the demo, the API, or the CLI.

## Caveats and recommendations

- Retrain on recent messages from the channel and the people the filter will serve before any real use; this project's domain-shift test shows that scores do not carry over between datasets.
- Re-tune the threshold whenever the expected spam rate changes.
- Track precision on flagged messages over time; spam wording drifts, and a model trained on 2011 data will fall behind.
- Known failures, the 6 missed spam messages and the 4 false positives on the test set, are analyzed in [`notebooks/03_error_analysis.ipynb`](notebooks/03_error_analysis.ipynb).
