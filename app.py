"""Streamlit demo: classify a message, explain the verdict, and adjust the threshold."""

import json

import pandas as pd
import streamlit as st

from src.predict import MODEL_PATH, ROOT, SpamFilter

METRICS_PATH = ROOT / 'models' / 'metrics.json'

st.set_page_config(page_title='SMS Spam Filter', page_icon='📩')


# The modified time is part of the cache key, so deploying a retrained model
# replaces the cached one instead of serving the old version until a reboot.
@st.cache_resource
def load_filter(modified):
    return SpamFilter(MODEL_PATH)


@st.cache_data
def load_metrics(modified):
    with open(METRICS_PATH) as f:
        return json.load(f)


spam_filter = load_filter(MODEL_PATH.stat().st_mtime)
tuned_threshold = spam_filter.threshold

EXAMPLES = {
    'Prize scam': (
        'WINNER! You have been selected for a free holiday voucher. Call 09061234567 now to claim, 150p per min'
    ),
    'Normal text': 'Running late, save me a seat and I will grab coffee after class',
    'Tricky one': 'Its Jen from the dating site, are you free tonight? My number is 07700900222 ;)',
}

st.title('📩 SMS Spam Filter')
st.caption('Word and character TF-IDF + logistic regression, trained on the UCI SMS Spam Collection.')

threshold = st.sidebar.slider(
    'Decision threshold',
    min_value=0.05,
    max_value=0.99,
    value=float(round(tuned_threshold, 3)),
    step=0.001,
    help='A message is flagged as spam when its spam probability is at or above this value.',
)
st.sidebar.write(
    'The default is the threshold tuned for about 98% precision on training data. '
    'Lower it to catch more spam, at the risk of flagging real messages.'
)

if 'text' not in st.session_state:
    st.session_state.text = ''

columns = st.columns(len(EXAMPLES))
for column, (label, example) in zip(columns, EXAMPLES.items(), strict=True):
    if column.button(label, use_container_width=True):
        st.session_state.text = example

text = st.text_area('Paste a message', key='text', height=140)
st.caption('Press Ctrl+Enter (or click outside the box) to classify.')

if text.strip():
    result = spam_filter.predict(text, threshold)
    probability = result.spam_probability
    if result.is_spam:
        st.error(f'Spam: {probability:.1%} spam probability')
    else:
        st.success(f'Not spam: {probability:.1%} spam probability')
    st.progress(min(max(probability, 0.0), 1.0))

    effects = spam_filter.explain(text)
    if not effects['toward_spam'] and not effects['toward_ham']:
        st.info(
            'None of the words in this message appeared in the training data, '
            'so the score comes from character patterns alone.'
        )
    else:
        left, right = st.columns(2)
        for column, title, rows in [
            (left, 'Pushes toward spam', effects['toward_spam']),
            (right, 'Pushes toward not spam', effects['toward_ham']),
        ]:
            column.subheader(title)
            column.dataframe(pd.DataFrame(rows, columns=['word', 'effect']).round(2), hide_index=True)
        st.caption('Only word features are listed; character patterns also add to the score.')

with st.expander('About this model'):
    metrics = load_metrics(METRICS_PATH.stat().st_mtime)
    spam = metrics['test_report']['spam']
    st.write(
        f'On a held-out test set of {int(spam["support"])} spam messages (plus 904 normal ones), '
        f'at the tuned threshold of {metrics["threshold"]:.3f}: '
        f'precision {spam["precision"]:.2f}, recall {spam["recall"]:.2f}. '
        'It was trained on SMS messages only, so it may not transfer to email.'
    )
