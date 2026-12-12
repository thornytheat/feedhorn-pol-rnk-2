FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY config /app/config
COPY src /app/src
COPY tests ./tests

EXPOSE 8080

CMD ["python3", "-m", "feedhorn_pol_rnk", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/tmp/feedhorn_ledger.sqlite3"]
