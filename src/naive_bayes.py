"""Multinomial Naive Bayes written from scratch, used as a baseline and checked against scikit-learn.

Scores are sums of log probabilities, to avoid underflow from multiplying many small numbers,
and Laplace smoothing (alpha) keeps one unseen word from zeroing out a whole class.
"""

import re
from collections import Counter

import numpy as np


def tokenize(text: str) -> list[str]:
    """Lowercase and split into runs of letters, digits, and apostrophes."""
    return re.findall(r"[a-z0-9']+", text.lower())


class NaiveBayes:
    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, texts: list[str], labels: list[int]) -> 'NaiveBayes':
        self.classes = sorted(set(labels))
        self.word_counts = {c: Counter() for c in self.classes}
        self.vocab = set()
        for text, label in zip(texts, labels, strict=True):
            tokens = tokenize(text)
            self.word_counts[label].update(tokens)
            self.vocab.update(tokens)
        n_docs = len(labels)
        doc_counts = Counter(labels)
        self.log_prior = {c: np.log(doc_counts[c] / n_docs) for c in self.classes}
        self.total_words = {c: sum(self.word_counts[c].values()) for c in self.classes}
        return self

    def _log_likelihood(self, token: str, c: int) -> float:
        """log P(token | class), with Laplace smoothing."""
        numerator = self.word_counts[c][token] + self.alpha
        denominator = self.total_words[c] + self.alpha * len(self.vocab)
        return np.log(numerator / denominator)

    def predict(self, texts: list[str]) -> list[int]:
        """Pick the class with the highest log prior plus summed log likelihoods."""
        predictions = []
        for text in texts:
            tokens = [t for t in tokenize(text) if t in self.vocab]
            scores = {c: self.log_prior[c] + sum(self._log_likelihood(t, c) for t in tokens) for c in self.classes}
            predictions.append(max(scores, key=scores.get))
        return predictions
