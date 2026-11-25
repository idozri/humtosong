# Hum-to-Song demo service (frozen-v1 matching config).
#
# Build:  docker build -t hum-to-song:frozen-v1 --build-arg GIT_SHA=$(git rev-parse --short HEAD) .
# Run:    docker run --rm -p 8000:8000 -v "$PWD/data:/data:ro" hum-to-song:frozen-v1
# The HumTrans MIDI references are NOT baked into the image (licence, size): mount the
# project data/ directory (needs reference_set.json and humtrans/midi/) at /data.
# Open http://localhost:8000/ (microphone access needs localhost or HTTPS).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NUMBA_CACHE_DIR=/tmp/numba \
    HTS_DATA_DIR=/data

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app

WORKDIR /app

# CPU-only torch AND torchaudio first, from the same index (torchcrepe imports torchaudio;
# the default PyPI Linux wheels are CUDA builds and torchaudio then fails to load)
RUN pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY src ./src
RUN pip install ".[service]"

ARG GIT_SHA=dev
ENV HTS_GIT_SHA=${GIT_SHA}

USER app
EXPOSE 8000

# start-period covers loading 1,000 MIDI contours and the numba/torch warm-up
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "humtosong.service.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
