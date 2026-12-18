import json
from pathlib import Path

import joblib
import pytest
from sklearn.metrics import confusion_matrix

from src.data import load_data, split_data

MODELS = Path(__file__).resolve().parent.parent / 'models'


@pytest.fixture(scope='module')
def artifact():
    return joblib.load(MODELS / 'model.joblib')


def test_saved_model_reproduces_reported_metrics(artifact):
    """The committed model, threshold, and metrics.json must agree."""
    metrics = json.loads((MODELS / 'metrics.json').read_text())
    _, X_test, _, y_test = split_data(load_data())
    probs = artifact['model'].predict_proba(X_test)[:, 1]
    predictions = (probs >= artifact['threshold']).astype(int)

    assert artifact['threshold'] == pytest.approx(metrics['threshold'])
    assert confusion_matrix(y_test, predictions).tolist() == metrics['confusion_matrix']
