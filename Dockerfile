# Sentinel — runs on Hugging Face Spaces (Docker SDK) or any container host.
# The trained model and the FAISS index live in a Hugging Face model repo and are downloaded at build time.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860 \
    HF_HOME=/app/.cache/huggingface
ARG MODEL_REPO=chakradhar91085/sentinel-distilbert-toxicity

WORKDIR /app

COPY requirements.txt .
# CPU-only torch at the version pinned in requirements.txt (PyPI's default Linux build pulls in CUDA, ~2 GB more)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' requirements.txt)" \
 && pip install --no-cache-dir -r requirements.txt

COPY . .
# Build with --build-arg MODEL_REPO= to skip the download and mount sentinel_model/ and sentinel_index/ at run time
RUN if [ -n "${MODEL_REPO}" ]; then \
      python -c "from huggingface_hub import snapshot_download as d; d('${MODEL_REPO}', local_dir='hub')" \
      && mv hub/sentinel_model hub/sentinel_index . && rm -rf hub; \
    fi \
 && python -c "from sentence_transformers import SentenceTransformer as S; S('all-MiniLM-L6-v2')" \
 && useradd -m sentinel && chown -R sentinel /app
USER sentinel

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
