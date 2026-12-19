from src.data import clean_text, group_key, load_data, split_data


def test_no_duplicate_messages_after_dedupe():
    df = load_data()
    assert df['text'].is_unique


def test_train_and_test_share_no_messages():
    X_train, X_test, _, _ = split_data(load_data())
    assert set(X_train).isdisjoint(set(X_test))


def test_no_near_duplicate_group_spans_train_and_test():
    X_train, X_test, _, _ = split_data(load_data())
    assert set(X_train.map(group_key)).isdisjoint(set(X_test.map(group_key)))


def test_split_is_stratified():
    df = load_data()
    _, _, y_train, y_test = split_data(df)
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_clean_text_decodes_entities_and_placeholder():
    assert clean_text('Tom &amp; Jerry') == 'Tom & Jerry'
    assert clean_text('I am &lt;#&gt; mins away') == 'I am 1 mins away'


def test_no_html_artifacts_after_cleaning():
    text = load_data()['text']
    assert not text.str.contains(r'&(?:lt|gt|amp);', regex=True).any()
    assert not text.str.contains('<#>', regex=False).any()


def test_group_key_matches_template_variants():
    assert group_key('Call 08001234567 NOW!') == group_key('call 08719998888 now')
