"""REST API for the spam filter.

Run locally with `python -m uvicorn src.api:app`, then open http://127.0.0.1:8000/docs.
"""

import json

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src import __version__
from src.predict import ROOT, SpamFilter

spam_filter = SpamFilter()
metrics = json.loads((ROOT / 'models' / 'metrics.json').read_text())

app = FastAPI(
    title='Spam Filter API',
    version=__version__,
    description='Classifies text messages as spam or not spam with a tuned TF-IDF + logistic regression model.',
)


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=2000, examples=['WINNER! Claim your free prize now, call 09061234567'])


class Prediction(BaseModel):
    spam_probability: float
    is_spam: bool
    threshold: float


class ModelInfo(BaseModel):
    version: str
    threshold: float
    test_precision: float
    test_recall: float
    test_messages: int


@app.get('/', include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url='/docs')


@app.get('/health')
def health() -> dict[str, str]:
    return {'status': 'ok'}


@app.get('/model', response_model=ModelInfo)
def model_info() -> ModelInfo:
    """The deployed model's version, decision threshold, and held-out test results."""
    spam = metrics['test_report']['spam']
    return ModelInfo(
        version=__version__,
        threshold=spam_filter.threshold,
        test_precision=spam['precision'],
        test_recall=spam['recall'],
        test_messages=int(metrics['test_report']['macro avg']['support']),
    )


@app.post('/predict', response_model=Prediction)
def predict(message: Message) -> Prediction:
    result = spam_filter.predict(message.text)
    return Prediction(spam_probability=result.spam_probability, is_spam=result.is_spam, threshold=result.threshold)
