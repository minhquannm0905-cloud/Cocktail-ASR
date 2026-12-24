# Cocktail-ASR service image (GPU).  Build:  docker build -t cocktail-asr .
# Run:    docker compose up         (see docker-compose.yml: GPU, model cache, API key)
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf TRANSFORMERS_OFFLINE=0
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[llm]"

# non-root user; uploads and results live in /data (a volume, purged by the service)
RUN useradd -m -u 1000 app && mkdir -p /data /models && chown -R app /data /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1

# segmentation checkpoint mounted at /models/seg.ckpt; drop --llm to run without summaries
CMD ["cocktail", "serve", "--host", "0.0.0.0", "--port", "8000", "--work-dir", "/data", \
     "--segmentation", "/models/seg.ckpt", "--guard", "full", "--llm", "Qwen/Qwen2.5-7B-Instruct", \
     "--retention-hours", "24"]
