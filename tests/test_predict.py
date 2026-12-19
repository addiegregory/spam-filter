import json

import pytest

from src.predict import SpamFilter, main


@pytest.fixture(scope='module')
def spam_filter():
    return SpamFilter()


def test_prediction_uses_the_tuned_threshold(spam_filter):
    result = spam_filter.predict('Ok see you at the library at 3')
    assert result.threshold == spam_filter.threshold
    assert 0.0 <= result.spam_probability <= 1.0


def test_threshold_override_changes_only_the_verdict(spam_filter):
    text = 'Its Jen from the dating site, are you free tonight? My number is 07700900222 ;)'
    strict, lenient = spam_filter.predict(text, threshold=0.99), spam_filter.predict(text, threshold=0.01)
    assert strict.spam_probability == lenient.spam_probability
    assert not strict.is_spam and lenient.is_spam


def test_explanation_lists_word_features_in_order(spam_filter):
    effects = spam_filter.explain('WINNER! Claim your free prize now, call 09061234567', top_k=3)
    spam_effects = [effect for _, effect in effects['toward_spam']]
    assert 0 < len(spam_effects) <= 3
    assert spam_effects == sorted(spam_effects, reverse=True)
    assert all(not word.startswith(('words__', 'chars__')) for word, _ in effects['toward_spam'])


def test_command_line_prints_json(capsys):
    main(['WINNER! Claim your free prize now, call 09061234567', '--json'])
    result = json.loads(capsys.readouterr().out)
    assert result['is_spam'] is True
