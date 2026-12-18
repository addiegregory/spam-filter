import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / 'models' / 'model.joblib'
METRICS_PATH = ROOT / 'models' / 'metrics.json'

st.set_page_config(page_title='SMS Spam Filter', page_icon='📩')


# The modified time is part of the cache key, so deploying a retrained model
# replaces the cached one instead of serving the old version until a reboot.
@st.cache_resource
def load_model(modified):
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics(modified):
    with open(METRICS_PATH) as f:
        return json.load(f)


artifact = load_model(MODEL_PATH.stat().st_mtime)
model, tuned_threshold = artifact['model'], artifact['threshold']
preprocess, classifier = model[:-1], model[-1]
feature_names = preprocess.get_feature_names_out()

EXAMPLES = {
    'Prize scam': 'WINNER! You have been selected for a free holiday voucher. Call 09061234567 now to claim, 150p per min',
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
for column, (label, example) in zip(columns, EXAMPLES.items()):
    if column.button(label, use_container_width=True):
        st.session_state.text = example

text = st.text_area('Paste a message', key='text', height=140)
st.caption('Press Ctrl+Enter (or click outside the box) to classify.')

if text.strip():
    probability = float(model.predict_proba([text])[0, 1])
    if probability >= threshold:
        st.error(f'Spam: {probability:.1%} spam probability')
    else:
        st.success(f'Not spam: {probability:.1%} spam probability')
    st.progress(min(max(probability, 0.0), 1.0))

    weights = preprocess.transform([text]).toarray()[0]
    present = weights.nonzero()[0]
    if len(present) == 0:
        st.info('None of the words in this message appeared in the training data, so the model falls back on its baseline.')
    else:
        effects = pd.DataFrame({
            'word': feature_names[present],
            'effect': weights[present] * classifier.coef_[0][present],
        })
        effects = effects[~effects.word.str.startswith('chars__')]  # character n-grams are hard to read, so show words only
        effects['word'] = effects.word.str.replace('words__', '', regex=False)
        toward_spam = effects[effects.effect > 0].nlargest(5, 'effect')
        toward_ham = effects[effects.effect < 0].nsmallest(5, 'effect')
        left, right = st.columns(2)
        left.subheader('Pushes toward spam')
        left.dataframe(toward_spam.round(2), hide_index=True)
        right.subheader('Pushes toward not spam')
        right.dataframe(toward_ham.round(2), hide_index=True)
        st.caption('Only word features are listed; character patterns also add to the score.')

with st.expander('About this model'):
    metrics = load_metrics(METRICS_PATH.stat().st_mtime)
    spam = metrics['test_report']['spam']
    st.write(
        f"On a held-out test set of {int(spam['support'])} spam messages (plus 904 normal ones), "
        f"at the tuned threshold of {metrics['threshold']:.3f}: "
        f"precision {spam['precision']:.2f}, recall {spam['recall']:.2f}. "
        'It was trained on SMS messages only, so it may not transfer to email.'
    )
