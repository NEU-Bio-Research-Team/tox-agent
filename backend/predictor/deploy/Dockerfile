# syntax=docker/dockerfile:1.7
# ToxPred prediction service.
#
# Build CPU: docker build -f backend/predictor/deploy/Dockerfile --build-arg TORCH_VARIANT=cpu -t toxpred .
#
# Model artifacts are deployment-owned and mounted or fetched before startup.
# The image carries manifests and code only; a missing/corrupt required artifact
# fails startup rather than being silently downloaded during a request.
ARG TORCH_VARIANT=cpu

# The digest, not the tag. `python:3.12-slim` is a different image next month,
# so a rebuild of this commit would be a different release — and this is the
# service whose output is a scientific measurement. Control and OCR were
# already pinned; this one was the exception, which is the wrong way round.
# Same digest as the control image. The OCR image stays on Python 3.10 (MolScribe pins
# torch 1.13.1, which has no cp312 wheel) and keeps its own.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PORT=8080 \
    MODELS_ROOT=/app/models \
    TOXPRED_MANIFEST=/app/registry/predictor-manifest.yaml \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=5

WORKDIR /app

# RDKit needs the cairo/freetype stack; curl is for the health probe.
RUN apt-get update && apt-get install -y --no-install-recommends \
      libxrender1 libxext6 libcairo2 libfontconfig1 libfreetype6 curl \
    && rm -rf /var/lib/apt/lists/*

ARG TORCH_VARIANT=cpu
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 600 --retries 5 torch==2.13.0+${TORCH_VARIANT} \
      --extra-index-url https://download.pytorch.org/whl/${TORCH_VARIANT}

# Every other dependency, pinned: requirements.lock is resolved from
# pyproject.toml (`make lock`) with torch left out, since the line above
# installs it for the chosen variant.
COPY backend/predictor/requirements.lock /app/requirements.lock
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 600 --retries 5 -r /app/requirements.lock

COPY backend/predictor/src/toxpred /app/toxpred
COPY backend/predictor/registry /app/registry
COPY backend/predictor/configs /app/configs
COPY backend/predictor/deploy/entrypoint.sh /app/deploy/entrypoint.sh
# Without this the image declared MODEL_ARTIFACTS_URI and had no way to act on
# it: the entrypoint verified artifacts it could never fetch (I27).
COPY backend/predictor/deploy/download_model_artifacts.py /app/deploy/download_model_artifacts.py

# Fail the build rather than the first request if the package cannot import.
RUN python -c "import toxpred; from toxpred.api.app import create_app; print('import OK')"

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
  CMD curl -fsS "http://localhost:${PORT}/health/live" || exit 1

ENTRYPOINT ["/app/deploy/entrypoint.sh"]
