FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RAG_DB_PATH=/data/chroma_db \
    RAG_MODEL_CACHE=/data/models

# Run as a non-root user
RUN useradd --create-home app && mkdir -p /data && chown app:app /data
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app . .
USER app

EXPOSE 8501
# 0.0.0.0 is the bind *inside* the container so Docker can forward to it.
# Exposure is controlled by the publish: compose maps it to 127.0.0.1 only.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
