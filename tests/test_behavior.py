"""Behavioral tests for the trained model, in the style of CheckList (Ribeiro et al., 2020).

Accuracy on a test set can hide specific failures, so these tests pin down behavior that
should hold for any acceptable model: clear cases are classified correctly, irrelevant edits
do not change the verdict, and adding spam cues raises the spam probability.
"""

import pytest

from src.predict import SpamFilter

CLEAR_SPAM = [
    'WINNER! You have been selected for a free holiday voucher. Call 09061234567 now to claim, 150p per min',
    'URGENT! Your mobile number has won a 2000 pound prize. To claim call 09050001234 before midnight',
    'Free entry in a weekly competition to win a new phone. Text WIN to 80086 now. T&Cs apply, 16+ only',
    'You have 1 new voicemail. Call 09061234567 to listen. Calls cost 150p per min',
    'Congratulations! You are awarded a free cruise. Reply YES to claim your prize now',
]
CLEAR_HAM = [
    'Running late, save me a seat and I will grab coffee after class',
    'Are you coming to dinner tonight? Mum is making lasagne',
    'Ok see you at the library at 3',
    "Can you send me the notes from today's lecture?",
    'Happy birthday! Hope you have an amazing day',
    'I got the job! Thanks for helping me prepare',
]
IRRELEVANT_EDITS = [
    ('WINNER! Call 09061234567 now to claim your free prize', 'WINNER! Call 09069998877 now to claim your free prize'),
    ('Hey Sam, are you free for lunch tomorrow?', 'Hey Priya, are you free for lunch tomorrow?'),
    ('Ok see you at the library at 3', 'OK SEE YOU AT THE LIBRARY AT 3'),
    ('Are you coming to dinner tonight?', 'Are you coming to dinner tonight?!'),
]
SPAM_CUES = [' Reply STOP to opt out, 150p per msg', ' Claim your free prize now, call 09061234567']


@pytest.fixture(scope='module')
def spam_filter():
    return SpamFilter()


@pytest.mark.parametrize('text', CLEAR_SPAM)
def test_clear_spam_is_flagged(spam_filter, text):
    assert spam_filter.predict(text).is_spam


@pytest.mark.parametrize('text', CLEAR_HAM)
def test_clear_ham_is_not_flagged(spam_filter, text):
    assert not spam_filter.predict(text).is_spam


@pytest.mark.parametrize(('original', 'edited'), IRRELEVANT_EDITS)
def test_irrelevant_edits_do_not_change_the_verdict(spam_filter, original, edited):
    before, after = spam_filter.predict(original), spam_filter.predict(edited)
    assert before.is_spam == after.is_spam
    assert abs(before.spam_probability - after.spam_probability) < 0.05


@pytest.mark.parametrize('cue', SPAM_CUES)
@pytest.mark.parametrize('text', CLEAR_HAM[:3])
def test_adding_spam_cues_raises_the_score(spam_filter, text, cue):
    assert spam_filter.spam_probability(text + cue) > spam_filter.spam_probability(text) + 0.5


@pytest.mark.xfail(strict=True, reason='Known limitation: the 2011 dataset predates bank and parcel phishing texts')
def test_modern_phishing_is_flagged(spam_filter):
    assert spam_filter.predict(
        'Your account will be closed today unless you confirm your details at secure-bank-login.info'
    ).is_spam
