FROM python:3.12-slim

ENV SCIRAG_HOME=/app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml LICENSE README.md ./
COPY src ./src
COPY data ./data
COPY benchmarks ./benchmarks

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

EXPOSE 8000

CMD ["uvicorn", "scirag.api:app", "--host", "0.0.0.0", "--port", "8000"]
