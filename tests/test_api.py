from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health():
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json() == {'status': 'ok'}


def test_predict_flags_obvious_spam():
    response = client.post('/predict', json={'text': 'WINNER! Claim your free prize now, call 09061234567'})
    assert response.status_code == 200
    body = response.json()
    assert body['is_spam'] is True
    assert 0.0 <= body['spam_probability'] <= 1.0


def test_predict_passes_normal_message():
    response = client.post('/predict', json={'text': 'Running late, save me a seat'})
    assert response.status_code == 200
    assert response.json()['is_spam'] is False


def test_predict_rejects_empty_text():
    response = client.post('/predict', json={'text': ''})
    assert response.status_code == 422