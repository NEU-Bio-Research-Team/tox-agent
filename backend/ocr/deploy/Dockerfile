# syntax=docker/dockerfile:1.7
# toxocr: optical chemical structure recognition (image -> SMILES).
#
# Build: docker build -f backend/ocr/deploy/Dockerfile -t toxocr backend/ocr
#
# Build context is this package's own directory — same three/four-boundary
# reasoning as toxagent-control's Dockerfile (ADR 0006): this image must not
# be able to import toxpred or toxagent-control even by accident.
#
# MolScribe declares torch<2.0 (see pyproject.toml and overrides.txt) but is run
# on torch 2.13.0 here, which is why the lock installs with --no-deps. This image
# still never shares a base with toxpred's or toxagent-control's (no torch at all):
# MolScribe's other old pins (timm 0.4.12, albumentations 1.1.0, numpy<2) are
# its own environment's business.
# Pinned by digest (2026-09-06) — W6-11, same reasoning as
# toxagent-control/deploy/Dockerfile.
FROM python:3.10-slim@sha256:fd76ade0c607f27677bc04be3c60749f400eedc941d9e72967e19a4cedff80c2

ENV PORT=8090 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=5

WORKDIR /app

# RDKit needs the cairo/freetype stack; MolScribe's opencv-python import
# needs libGL even headless (the pure "-headless" opencv package is not what
# molscribe's own dependency pins in); curl is for the health probe.
RUN apt-get update && apt-get install -y --no-install-recommends \
      libxrender1 libxext6 libcairo2 libfontconfig1 libfreetype6 \
      libgl1 libglib2.0-0 libsm6 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# --extra-index-url, not --index-url: the latter replaces PyPI entirely, and
# torch's own wheel index does not host its transitive build dependencies
# (e.g. typing-extensions) — a clean image (unlike a conda env that already
# has them) then fails trying to build one from source.
ARG TORCH_VARIANT=cpu
RUN --mount=type=cache,target=/root/.cache/pip pip install torch==2.13.0+${TORCH_VARIANT} torchvision==0.28.0+${TORCH_VARIANT} --extra-index-url https://download.pytorch.org/whl/${TORCH_VARIANT}

# torchvision is installed with it: the PyPI wheel the lock would otherwise pull
# is a CUDA build, and against CPU torch it fails to import (torchvision::nms).

# Every other dependency, pinned: requirements.lock is resolved from
# pyproject.toml (`make lock`) with torch left out, since the line above
# installs it for the chosen variant (TORCH_VARIANT must be one that torch 2.13.0
# publishes). It pins numpy 1.x, which molscribe's own pinned dependencies (timm,
# albumentations 1.1.0) need. --no-deps: the lock is complete, and without it pip
# would honour molscribe's torch<2.0 and replace the torch installed above.
COPY requirements.lock /app/requirements.lock
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-deps -r /app/requirements.lock

# The source follows the same src layout as the predictor. Copy just the
# package, rather than turning deployment files and tests into importable code.
COPY src/toxocr /app/toxocr/
ENV PYTHONPATH=/app
ENV LD_LIBRARY_PATH=/usr/local/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu

# Fail the build rather than the first request if the package cannot import.
# This never touches molscribe/torch's model-loading path — that import is
# lazy, inside MolScribePredictor.load() (scientific/molscribe_predictor.py).
RUN python -c "from toxocr.api.app import create_app; print('import OK')"

EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -fsS "http://localhost:${PORT}/health/ready" || exit 1

# CUDA 11.7/cuDNN resolves the unversioned driver name, while the NVIDIA
# container runtime commonly mounts only libcuda.so.1. Create the compatible
# link after the runtime mount is present, at container startup.
CMD ["sh", "-c", "driver_lib=$(ldconfig -p | awk '/libcuda\\.so\\.1/{print $NF; exit}'); if [ -n \"$driver_lib\" ] && [ ! -e /usr/local/lib/libcuda.so ]; then ln -s \"$driver_lib\" /usr/local/lib/libcuda.so; fi; exec uvicorn toxocr.api.app:app --host 0.0.0.0 --port ${PORT}"]
