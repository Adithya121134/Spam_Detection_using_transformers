FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/tmp/hf
WORKDIR /app
COPY requirements-web.txt .
RUN pip install -r requirements-web.txt
COPY src ./src
COPY api ./api
COPY web ./web
# Trained model folder (or set MODEL_DIR to a Hugging Face Hub id instead)
COPY models ./models
ENV MODEL_DIR=models/spam-distilbert
EXPOSE 7860
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
