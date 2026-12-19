"""Train the spam filter, choose its decision threshold, and evaluate it once on the test set.

    python -m src.train                       # the shipped settings
    python -m src.train --target-precision 0.99

Regularization is tuned with grouped 5-fold cross-validation on the training set, and the
threshold is the lowest one whose cross-validated precision reaches the target. The test set
is used only for the final report. Writes models/model.joblib and models/metrics.json.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, make_pipeline

from src.data import group_key, load_data, split_data

ROOT = Path(__file__).resolve().parent.parent
# Same target as v1 and v2, for a like-for-like comparison. In v3, 99% would cost about 4 points of recall.
TARGET_PRECISION = 0.98


def main(target_precision: float = TARGET_PRECISION) -> None:
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    groups = X_train.map(group_key)  # keep near-duplicates in one fold

    # 1. Tune regularization strength on the training set only (alpha = 1/C)
    features = FeatureUnion(
        [
            ('words', TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            ('chars', TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3)),
        ]
    )
    pipe = make_pipeline(features, LogisticRegression(max_iter=1000))

    grid = GridSearchCV(
        pipe,
        {'logisticregression__alpha': [0.01, 0.001, 0.0001, 0.00001]},
        cv=cv,
        scoring='f1',
    )

    grid.fit(X_train, y_train, groups=groups)
    best = grid.best_estimator_
    print('Best params:', grid.best_params_)

    # 2. Threshold options, from cross-validated predictions on the training set
    cv_probs = cross_val_predict(best, X_train, y_train, cv=cv, groups=groups, method='predict_proba')[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, cv_probs)
    print('\nPrecision target -> threshold, cross-validated recall')
    for target in [0.95, 0.98, 0.99, 0.995]:
        ok = np.where(precision[:-1] >= target)[0]
        if len(ok):
            print(f'  {target}: threshold {thresholds[ok[0]]:.3f}, recall {recall[ok[0]]:.3f}')
    ok = np.where(precision[:-1] >= target_precision)[0]
    threshold = float(thresholds[ok[0]]) if len(ok) else 0.5
    print('Chosen threshold:', round(threshold, 3))

    # 3. Final evaluation on the held-out test set, at the chosen and the default 0.5 threshold
    names = ['ham', 'spam']
    probs = best.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    default_preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y_test, preds)
    cm_default = confusion_matrix(y_test, default_preds)

    print(f'\nTEST SET, threshold {threshold:.3f}')
    print(classification_report(y_test, preds, target_names=names))
    print(cm)
    print('\nTEST SET, default threshold 0.5')
    print(classification_report(y_test, default_preds, target_names=names))
    print(cm_default)

    # 4. Save the model and the metrics
    (ROOT / 'models').mkdir(exist_ok=True)
    joblib.dump({'model': best, 'threshold': threshold}, ROOT / 'models' / 'model.joblib')
    metrics = {
        'threshold': threshold,
        'best_params': grid.best_params_,
        'test_report': classification_report(y_test, preds, target_names=names, output_dict=True),
        'confusion_matrix': cm.tolist(),
        'test_report_default_threshold': classification_report(
            y_test, default_preds, target_names=names, output_dict=True
        ),
        'confusion_matrix_default_threshold': cm_default.tolist(),
    }
    with open(ROOT / 'models' / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--target-precision',
        type=float,
        default=TARGET_PRECISION,
        help='cross-validated precision the threshold must reach (default: %(default)s)',
    )
    main(parser.parse_args().target_precision)
