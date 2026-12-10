FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CHAT_MODEL=nvidia_nim/meta/llama-3.1-70b-instruct

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . ./
RUN pip install --no-cache-dir -e .

EXPOSE 8501
VOLUME ["/app/.cache"]

ENTRYPOINT ["streamlit", "run", "src/tapal/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
