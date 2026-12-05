FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend/src

WORKDIR /app

# Install pinned dependencies first for Docker layer caching
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Copy configuration, dataset, and backend source
COPY configs/ configs/
COPY data/ data/
COPY backend/ backend/

# Train the ML pipeline at build time so the container owns its own model artifacts
RUN python -m churn.cli train

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
