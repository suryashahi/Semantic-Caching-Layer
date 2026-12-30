FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    HOST=0.0.0.0 \
    PORT=8000 \
    CACHE_BACKEND=sqlite \
    SQLITE_PATH=/app/data/semantic_cache.db \
    EMBEDDING_PROVIDER=sentence_transformers \
    EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 \
    EMBEDDING_DIM=384 \
    SIMILARITY_THRESHOLD=0.82 \
    LLM_PROVIDER=gemini \
    GEMINI_MODEL=gemini-2.5-flash \
    RATE_LIMIT_PER_MIN=10

WORKDIR /app

# Install CPU-only PyTorch first to keep the image lean and fast on Azure Container Apps.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download BAAI/bge-small-en-v1.5 during image build for fast cold starts.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')"

COPY app ./app
COPY scripts ./scripts
COPY tests/data ./tests/data
RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
