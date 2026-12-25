# Cocktail-ASR service image (GPU).  Build:  docker build -t cocktail-asr .
# Run:    docker compose up         (see docker-compose.yml: GPU, model cache, API key)
# torch 2.8: pyannote.audio>=4 requires torch>=2.8 (an older base image makes pip pull a second torch)
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf TRANSFORMERS_OFFLINE=0
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# pin torch/torchaudio to the CUDA build shipped in the base image so resolving the other
# dependencies never replaces it; then fail the build early if the stack does not import
# (meeteval ships only a source package: the compiler is installed and removed in the same layer)
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
 && python -c "import torch; print('torch==' + torch.__version__.split('+')[0])" > /tmp/constraints.txt \
 && echo "torchaudio==2.8.0" >> /tmp/constraints.txt \
 && pip install -c /tmp/constraints.txt ".[llm]" \
 && apt-get purge -y build-essential && apt-get autoremove -y && rm -rf /var/lib/apt/lists/* \
 && python -c "import torch, torchaudio, pyannote.audio, transformers, cocktail.api; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

# non-root user; uploads and results live in /data (a volume, purged by the service)
RUN useradd -m -u 1000 app && mkdir -p /data /models && chown -R app /data /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1

# web UI at http://localhost:8000/ , API docs at /docs
# segmentation checkpoint mounted at /models/seg.ckpt; drop --llm to run without summaries
# try it without a GPU or models:  docker run -p 8000:8000 cocktail-asr cocktail serve --fake --llm dummy --host 0.0.0.0
CMD ["cocktail", "serve", "--host", "0.0.0.0", "--port", "8000", "--work-dir", "/data", \
     "--segmentation", "/models/seg.ckpt", "--guard", "full", "--llm", "Qwen/Qwen2.5-7B-Instruct", \
     "--retention-hours", "24"]
