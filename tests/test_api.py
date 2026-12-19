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


def test_root_redirects_to_docs():
    response = client.get('/', follow_redirects=False)
    assert response.status_code in (307, 308)
    assert response.headers['location'] == '/docs'


def test_model_info_matches_the_saved_model():
    info = client.get('/model').json()
    assert info['threshold'] == client.post('/predict', json={'text': 'hi'}).json()['threshold']
    assert info['test_messages'] == 1035
    assert 0.0 < info['test_precision'] <= 1.0
