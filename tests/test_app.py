from pathlib import Path

import joblib
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def app():
    return AppTest.from_file(str(ROOT / 'app.py'), default_timeout=60).run()


def test_app_starts_at_the_tuned_threshold(app):
    threshold = joblib.load(ROOT / 'models' / 'model.joblib')['threshold']
    assert not app.exception
    assert app.sidebar.slider[0].value == pytest.approx(threshold, abs=0.001)


def test_app_flags_a_prize_scam(app):
    app.button[0].click().run()
    assert not app.exception
    assert app.error[0].value.startswith('Spam')


def test_app_passes_a_normal_message(app):
    app.button[1].click().run()
    assert not app.exception
    assert app.success[0].value.startswith('Not spam')
