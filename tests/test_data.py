from src.data import load_data, split_data


def test_no_duplicate_messages_after_dedupe():
    df = load_data()
    assert df['text'].is_unique


def test_train_and_test_share_no_messages():
    X_train, X_test, _, _ = split_data(load_data())
    assert set(X_train).isdisjoint(set(X_test))


def test_split_is_stratified():
    df = load_data()
    _, _, y_train, y_test = split_data(df)
    assert abs(y_train.mean() - y_test.mean()) < 0.01