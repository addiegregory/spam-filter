from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent / 'data' / 'SMSSpamCollection'


def load_data(path=DATA_PATH, dedupe=True):
    df = pd.read_csv(path, sep='\t', names=['label', 'text'], encoding='latin-1', quoting=3)
    if dedupe:
        df = df.drop_duplicates('text').reset_index(drop=True)
    df['y'] = (df['label'] == 'spam').astype(int)
    return df


def split_data(df, test_size=0.2, seed=42):
    return train_test_split(
        df['text'], df['y'], test_size=test_size, stratify=df['y'], random_state=seed
    )