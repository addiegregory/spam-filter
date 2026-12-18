FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/ src/
COPY models/model.joblib models/model.joblib
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]