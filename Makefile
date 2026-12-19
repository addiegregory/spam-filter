# Shortcuts for common tasks. On Windows without `make`, run the command after each target directly.
.PHONY: install test lint format train app api predict docker

install:  ## install runtime and development dependencies
	python -m pip install -r requirements-dev.txt

test:  ## run all tests
	python -m pytest

lint:  ## check code style and formatting, as CI does
	python -m ruff check .
	python -m ruff format --check .

format:  ## fix formatting and safe lint issues
	python -m ruff format .
	python -m ruff check --fix .

train:  ## retrain the model (overwrites models/model.joblib and models/metrics.json)
	python -m src.train

app:  ## run the Streamlit demo at http://localhost:8501
	python -m streamlit run app.py

api:  ## run the REST API at http://127.0.0.1:8000/docs
	python -m uvicorn src.api:app --reload

predict:  ## classify a message: make predict MSG="WINNER! Claim your prize"
	python -m src.predict "$(MSG)"

docker:  ## build and run the API container at http://localhost:8000/docs
	docker build -t spam-filter-api .
	docker run --rm -p 8000:8000 spam-filter-api
