FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    DB_PATH=/app/.cache/tapal.db \
    CHROMA_DIR=/app/.cache/chroma \
    TAPAL_PROGRESS_DB=/app/.cache/progress.db \
    MODEL_PROVIDER=ollama

WORKDIR /app

# Dependencies first so the layer is cached across code changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . ./
RUN pip install --no-cache-dir -e . \
    && useradd --create-home --uid 10001 tapal \
    && mkdir -p /app/.cache \
    && chown -R tapal:tapal /app

USER tapal

EXPOSE 8501
VOLUME ["/app/.cache"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health').read()" || exit 1

ENTRYPOINT ["python", "-m", "streamlit", "run", "src/tapal/app.py", \
            "--server.address=0.0.0.0", "--server.port=8501", \
            "--server.headless=true"]
