"""Load the trained spam filter and classify messages.

The Streamlit app, the REST API, and the command line all use this module, so they
always agree on the model, the threshold, and the explanation of each verdict.

Command line:
    python -m src.predict "WINNER! Claim your free prize now, call 09061234567"
    python -m src.predict "Running late, save me a seat" --json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / 'models' / 'model.joblib'

WordEffect = tuple[str, float]


@dataclass(frozen=True)
class Prediction:
    spam_probability: float
    is_spam: bool
    threshold: float


class SpamFilter:
    """The saved scikit-learn pipeline plus its tuned decision threshold."""

    def __init__(self, path: Path = MODEL_PATH) -> None:
        artifact = joblib.load(path)
        self.model = artifact['model']
        self.threshold = float(artifact['threshold'])
        self._features, self._classifier = self.model[:-1], self.model[-1]
        self._feature_names = self._features.get_feature_names_out()

    def spam_probability(self, text: str) -> float:
        return float(self.model.predict_proba([text])[0, 1])

    def predict(self, text: str, threshold: float | None = None) -> Prediction:
        """Classify one message, using the tuned threshold unless another is given."""
        threshold = self.threshold if threshold is None else threshold
        probability = self.spam_probability(text)
        return Prediction(probability, probability >= threshold, threshold)

    def explain(self, text: str, top_k: int = 5) -> dict[str, list[WordEffect]]:
        """Return the word features that push a message toward spam and toward not spam.

        A feature's effect is its TF-IDF weight in this message times the model's
        coefficient for it: its contribution to the log-odds of spam. Character n-grams
        also contribute but are hard to read, so only word features are listed.
        """
        weights = self._features.transform([text]).toarray()[0]
        coefficients = self._classifier.coef_[0]
        effects = [
            (self._feature_names[i].removeprefix('words__'), float(weights[i] * coefficients[i]))
            for i in weights.nonzero()[0]
            if not self._feature_names[i].startswith('chars__')
        ]
        toward_spam = sorted((e for e in effects if e[1] > 0), key=lambda e: e[1], reverse=True)
        toward_ham = sorted((e for e in effects if e[1] < 0), key=lambda e: e[1])
        return {'toward_spam': toward_spam[:top_k], 'toward_ham': toward_ham[:top_k]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Classify text messages as spam or not spam.')
    parser.add_argument('messages', nargs='+', help='one or more messages, each in quotes')
    parser.add_argument('--threshold', type=float, help='override the tuned decision threshold')
    parser.add_argument('--json', action='store_true', help='print one JSON object per message')
    args = parser.parse_args(argv)

    spam_filter = SpamFilter()
    for text in args.messages:
        result = spam_filter.predict(text, args.threshold)
        if args.json:
            print(json.dumps({'text': text, **asdict(result)}))
        else:
            verdict = 'SPAM    ' if result.is_spam else 'NOT SPAM'
            print(f'{verdict}  {result.spam_probability:6.1%}  {text}')


if __name__ == '__main__':
    main()
