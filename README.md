# SMS Spam Filter

[![CI](https://github.com/addiegregory/spam-filter/actions/workflows/tests.yml/badge.svg)](https://github.com/addiegregory/spam-filter/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-Streamlit-ff4b4b)](https://spam-filter-kc3k5rgcdbxzpxgbs4p7gd.streamlit.app/)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

A text-message spam classifier that catches **95% of spam** while flagging **4 of 904 real messages** on a held-out test set, evaluated so that no test message has a near-copy in training. It ships as a live web demo, a REST API in Docker, and a command-line tool, with a model card and a log of every experiment behind it.

**[Try the live demo](https://spam-filter-kc3k5rgcdbxzpxgbs4p7gd.streamlit.app/)** · **[Model card](MODEL_CARD.md)** · **[Experiment log](docs/EXPERIMENTS.md)**

![App screenshot](reports/figures/app_screenshot.png)

## At a glance

| | |
|---|---|
| **Precision** | 0.969: 125 of 129 flagged messages were spam (95% interval 0.92 to 0.99) |
| **Recall** | 0.954: 125 of 131 spam messages caught (95% interval 0.90 to 0.98) |
| **Model** | Word and character TF-IDF + logistic regression, 0.9 MB, about 2.4 ms per message on a laptop CPU |
| **Compared against** | Naive Bayes (written from scratch), linear SVM, sentence embeddings, a blend, and fine-tuned DistilBERT |
| **Serving** | Streamlit app with per-word explanations · FastAPI service in Docker · CLI |
| **Quality checks** | 45 tests, including leakage checks and behavioral tests of the model · CI runs lint, tests, and a Docker smoke test |

## Highlights

- **Found and fixed two data leaks.** A placeholder that appeared only in real messages gave away the label, and 98 spam messages were near-copies of shared templates that a random split scatters across train and test. v3 removes the placeholder and splits by template, trading a slightly lower score for one that can be trusted.
- **Let the errors choose the features.** Reading v1's missed spam (misspellings, garbled links, one-off phone numbers) led to character n-grams, which cut missed spam in cross-validation from 53 to 23 of 522.
- **Tuned for the cost of mistakes.** Losing a real message is worse than seeing a spam one, so the threshold targets 98% precision, chosen from cross-validation, never from the test set.
- **Tested heavier models and kept the simple one.** A sentence-embedding blend gained less than a bar set before running, and fine-tuned DistilBERT matched the ranking at 300 times the size. Neither shipped.
- **Measured the limits.** The same model on email does no better than guessing, and a known gap (modern phishing) is pinned in the test suite as an expected failure.
- **Built the basics by hand.** Naive Bayes written from scratch makes identical predictions to scikit-learn's on all 1,035 test messages.

## How it works

```mermaid
flowchart LR
    A["SMS Spam Collection<br/>5,574 messages"] --> B["Clean<br/>decode entities,<br/>remove leaking placeholder"]
    B --> C["Deduplicate<br/>5,171 messages"]
    C --> D["Split by template group<br/>4,136 train / 1,035 test"]
    D --> E["Grouped 5-fold CV<br/>tune regularization,<br/>threshold for 98% precision"]
    E --> F[("model.joblib<br/>metrics.json")]
    D -.->|"test set, used once"| G["Final evaluation"]
    F --> G
    F --> H["src/predict.py"]
    H --> I["Streamlit app"]
    H --> J["FastAPI + Docker"]
    H --> K["CLI"]
```

Training ([`src/train.py`](src/train.py)) tunes the model and its threshold on the training set alone, then reports once on the test set. One shared module ([`src/predict.py`](src/predict.py)) loads the saved model for the app, the API, and the CLI, so all three give the same verdict and the same explanation.

## Results

| Threshold | Precision | Recall | F1 | Real messages flagged | Spam missed |
|---|---|---|---|---|---|
| **0.434 (98% precision target)** | **0.969** | **0.954** | **0.962** | **4 of 904** | **6 of 131** |
| 0.5 (default) | 0.977 | 0.954 | 0.965 | 3 of 904 | 6 of 131 |

Cross-validation predicted about 98% precision and 95% recall at the chosen threshold, so the estimate held up. The default cutoff happens to do one message better on this test set, which is within noise; the threshold stays as chosen before testing.

<p>
  <img src="reports/figures/confusion_matrix.png" alt="Confusion matrix" width="45%">
  <img src="reports/figures/pr_curve.png" alt="Precision-recall curve" width="45%">
</p>

### How the model got here

Each step answered a question, and each decision is backed by a notebook. Full numbers are in the [experiment log](docs/EXPERIMENTS.md).

| Step | Question | Finding | Decision |
|---|---|---|---|
| v1 · [02](notebooks/02_models.ipynb) | Which model? | Logistic regression looked weak only because it was over-regularized; loosened, it matched the SVM (cross-validated F1 0.937 vs. 0.941) | Logistic regression, for its probabilities |
| v2 · [03](notebooks/03_error_analysis.ipynb), [04](notebooks/04_feature_experiments.ipynb) | What do the errors have in common? | Misspellings and odd tokens beat word features; character n-grams raised recall at 98% precision from 0.898 to 0.956 | Add character n-grams |
| [05](notebooks/05_embeddings.ipynb) | Would sentence embeddings do better? | 0.910, below v2's 0.956; they blur the surface cues that mark SMS spam | Keep v2 |
| v3 · [01](notebooks/01_eda.ipynb) | Are the scores inflated? | A label-leaking placeholder and template near-copies; fixing both moved the estimate from 0.956 to 0.950 | Clean the data and split by template |
| [06](notebooks/06_domain_shift.ipynb) | Does it work on email? | No: precision 0.478 on email, the same as the share of spam | Document the limit |
| [07](notebooks/07_blend.ipynb) | Is a blend with embeddings worth shipping? | +0.014 recall, below the +0.02 bar set beforehand; +763 MB of packages | Keep v3 |
| [08](notebooks/08_distilbert.ipynb) | Does fine-tuned DistilBERT win? | Similar ranking (average precision 0.987 vs. 0.980) at 300 times the size; its threshold missed 28 spam to v3's 6 | Keep v3 |

## Design decisions

- **Precision first.** A filter that hides real messages loses users faster than one that lets a little spam through. The threshold is the lowest one whose cross-validated precision reaches 98%; the app's slider shows what moving it costs.
- **A linear model over a transformer.** On this task, word and character TF-IDF with logistic regression matched DistilBERT's ranking at 1/300 of the size and 1/10 of the latency, and its weights explain each verdict word by word.
- **Group-aware splits.** Template spam ("Call 0871... to claim") is common, so near-copies are kept on one side of every split and fold. Otherwise the model is graded partly on messages it has effectively seen.
- **One-shot test set.** Every choice of features, regularization, and threshold comes from cross-validation; the test set is read once per version.

## Quickstart

Requires Python 3.12 or newer.

```bash
git clone https://github.com/addiegregory/spam-filter.git
cd spam-filter
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements-dev.txt
python -m pytest                   # 45 tests plus 1 expected failure (a documented limitation)
python -m streamlit run app.py     # demo at http://localhost:8501
```

The trained model is in `models/`, so nothing needs training first. With `make` installed, `make test`, `make lint`, `make format`, `make train`, `make app`, `make api`, and `make docker` wrap the commands below; run `python -m src.train --help` for training options.

## Usage

**Command line**

```console
$ python -m src.predict "WINNER! Claim your free prize now, call 09061234567" "Running late, save me a seat"
SPAM      100.0%  WINNER! Claim your free prize now, call 09061234567
NOT SPAM    0.0%  Running late, save me a seat
```

Add `--json` for machine-readable output or `--threshold 0.3` to override the tuned threshold.

**REST API**

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn src.api:app      # interactive docs at http://127.0.0.1:8000/docs
```

| Endpoint | Method | Returns |
|---|---|---|
| `/predict` | POST | Spam probability, verdict, and threshold for `{"text": "..."}` (1 to 2,000 characters; empty text returns 422) |
| `/model` | GET | Model version, threshold, and held-out test precision and recall |
| `/health` | GET | `{"status": "ok"}` |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "WINNER! Claim your free prize now, call 09061234567"}'
# {"spam_probability":0.9999995674661767,"is_spam":true,"threshold":0.4339233305865403}
```

**Docker**

```bash
docker build -t spam-filter-api .
docker run -p 8000:8000 spam-filter-api   # then open http://localhost:8000/docs
```

The image runs as a non-root user with a health check, and CI builds it and checks a live prediction on every push.

**Retraining**

`python -m src.train` rebuilds `models/model.joblib` and `models/metrics.json`; a test then checks that the saved model reproduces the saved metrics exactly. Notebooks 05, 07, and 08 also need `python -m pip install sentence-transformers` (which installs PyTorch), and notebook 06 downloads the Enron-Spam email data.

## Testing

| Test file | What it checks |
|---|---|
| [`test_data.py`](tests/test_data.py) | No duplicates, no message or near-duplicate group in both train and test, stratified split, entity cleanup |
| [`test_model.py`](tests/test_model.py) | The committed model and threshold reproduce `metrics.json` exactly |
| [`test_behavior.py`](tests/test_behavior.py) | Behavioral tests in the style of CheckList: clear cases, edits that should not matter (a phone number, a name, letter case), spam cues that should raise the score, and a pinned known failure |
| [`test_predict.py`](tests/test_predict.py), [`test_api.py`](tests/test_api.py), [`test_app.py`](tests/test_app.py) | The CLI, the API's endpoints and validation, and the Streamlit app end to end |
| [`test_naive_bayes.py`](tests/test_naive_bayes.py) | The from-scratch Naive Bayes |

## Project structure

```
spam-filter/
├── app.py                  Streamlit demo
├── src/
│   ├── data.py             loading, cleaning, group-aware split
│   ├── train.py            tuning, threshold selection, final evaluation
│   ├── predict.py          shared predictor and CLI
│   ├── api.py              FastAPI service
│   └── naive_bayes.py      Naive Bayes from scratch
├── notebooks/              01 to 08: EDA, models, error analysis, experiments
├── tests/                  unit, data, model, behavioral, API, and app tests
├── models/                 model.joblib, metrics.json
├── docs/EXPERIMENTS.md     full experiment log
├── MODEL_CARD.md           intended use, metrics, limitations
├── reports/                figures and the model comparison table
├── Dockerfile, Makefile, pyproject.toml
└── requirements*.txt       app, API, and development dependencies
```

## Limitations and next steps

The [model card](MODEL_CARD.md) covers these in full. In short: the data is from around 2011, so modern bank and parcel phishing scores near zero; the model does not transfer to email; most real messages come mostly from Singaporean students and most spam from a UK forum, so dialect partly stands in for legitimacy; and with 131 test spam messages, one message is about 0.8 points of recall.

With more time, I would collect recent, labeled SMS (including phishing) to retrain and re-test, measure performance by dialect, calibrate the probabilities so the threshold transfers to other spam rates, and log flagged messages to watch precision drift after deployment.

## Credits

Dataset: [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), UCI Machine Learning Repository, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Introduced in T. A. Almeida, J. M. Gómez Hidalgo, and A. Yamakami, "Contributions to the Study of SMS Spam Filtering: New Collection and Results," ACM Symposium on Document Engineering, 2011.

Email data for notebook 06: the Enron-Spam corpus (V. Metsis, I. Androutsopoulos, and G. Paliouras, "Spam Filtering with Naive Bayes - Which Naive Bayes?", CEAS 2006), downloaded at run time from [MWiechmann/enron_spam_data](https://github.com/MWiechmann/enron_spam_data) and not stored in this repo.

Behavioral tests follow the approach of M. T. Ribeiro, T. Wu, C. Guestrin, and S. Singh, "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList," ACL 2020. The model card follows M. Mitchell et al., "Model Cards for Model Reporting," FAT* 2019.
