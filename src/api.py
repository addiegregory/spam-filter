from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
artifact = joblib.load(ROOT / 'models' / 'model.joblib')
model, threshold = artifact['model'], artifact['threshold']

app = FastAPI(title='Spam Filter API', version='1.0')


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Prediction(BaseModel):
    spam_probability: float
    is_spam: bool
    threshold: float


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/predict', response_model=Prediction)
def predict(message: Message):
    probability = float(model.predict_proba([message.text])[0, 1])
    return Prediction(
        spam_probability=probability,
        is_spam=probability >= threshold,
        threshold=threshold,
    )