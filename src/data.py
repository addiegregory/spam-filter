"""Load, clean, and split the SMS Spam Collection."""

import html
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent / 'data' / 'SMSSpamCollection'


def clean_text(text: str) -> str:
    """Decode HTML entities and replace the dataset's number placeholder.

    The raw file stores some characters as HTML entities (&lt;, &gt;, &amp;), and
    the anonymized-number placeholder &lt;#&gt; appears only in ham messages, so it
    acts as a label leak. It is replaced with a plain digit, a neutral stand-in.
    """
    return html.unescape(text).replace('<#>', '1')


def load_data(path: Path = DATA_PATH, dedupe: bool = True, clean: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path, sep='\t', names=['label', 'text'], encoding='utf-8', quoting=3)
    if clean:
        df['text'] = df['text'].map(clean_text)
    if dedupe:
        df = df.drop_duplicates('text').reset_index(drop=True)
    df['y'] = (df['label'] == 'spam').astype(int)
    return df


def group_key(text: str) -> str:
    """Collapse case, digits, and punctuation so template variants share one key."""
    text = re.sub(r'\d+', '0', text.lower())
    text = re.sub(r'[^a-z0 ]+', ' ', text)
    return ' '.join(text.split())


def split_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42, grouped: bool = True):
    """Stratified train/test split. With grouped=True, near-duplicates stay on one side."""
    if not grouped:
        return train_test_split(df['text'], df['y'], test_size=test_size, stratify=df['y'], random_state=seed)
    groups = df['text'].map(group_key)
    splitter = StratifiedGroupKFold(n_splits=round(1 / test_size), shuffle=True, random_state=seed)
    train_idx, test_idx = next(splitter.split(df['text'], df['y'], groups))
    return (
        df['text'].iloc[train_idx],
        df['text'].iloc[test_idx],
        df['y'].iloc[train_idx],
        df['y'].iloc[test_idx],
    )
