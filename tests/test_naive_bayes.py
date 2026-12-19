from src.naive_bayes import NaiveBayes, tokenize


def test_tokenize_lowercases_and_splits():
    assert tokenize('Hello, WORLD 123!') == ['hello', 'world', '123']


def test_learns_obvious_pattern():
    texts = ['win free money now', 'free prize win', 'lunch at noon', 'see you at lunch']
    labels = [1, 1, 0, 0]
    nb = NaiveBayes().fit(texts, labels)
    assert nb.predict(['free money']) == [1]
    assert nb.predict(['lunch tomorrow']) == [0]


def test_unseen_words_do_not_crash():
    nb = NaiveBayes().fit(['win free money', 'lunch at noon'], [1, 0])
    assert nb.predict(['zzzz qqqq']) in ([0], [1])
    assert nb.predict(['']) in ([0], [1])
