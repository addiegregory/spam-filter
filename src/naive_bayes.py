import re
from collections import Counter

import numpy as np


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


class NaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        self.word_counts = {c: Counter() for c in self.classes}
        self.vocab = set()
        for text, label in zip(texts, labels):
            tokens = tokenize(text)
            self.word_counts[label].update(tokens)
            self.vocab.update(tokens)
        n_docs = len(labels)
        doc_counts = Counter(labels)
        self.log_prior = {c: np.log(doc_counts[c] / n_docs) for c in self.classes}
        self.total_words = {c: sum(self.word_counts[c].values()) for c in self.classes}
        return self

    def _log_likelihood(self, token, c):
        numerator = self.word_counts[c][token] + self.alpha
        denominator = self.total_words[c] + self.alpha * len(self.vocab)
        return np.log(numerator / denominator)

    def predict(self, texts):
        predictions = []
        for text in texts:
            tokens = [t for t in tokenize(text) if t in self.vocab]
            scores = {
                c: self.log_prior[c] + sum(self._log_likelihood(t, c) for t in tokens)
                for c in self.classes
            }
            predictions.append(max(scores, key=scores.get))
        return predictions