# syntax=docker/dockerfile:1
#
# MuLaCover Engine — RunPod Serverless worker image (re-creation v2).
#
# MuLaCover (HeartMuLa team) transcribes a reference song into a symbolic
# lead sheet (melody + chords + drums via YourMT3 + ChordNet) and the
# HeartMuLa backbone re-sings it in a new style. EVERY download in this
# file happens where this Dockerfile is built — inside GitHub Actions.
# The weights are baked into the image there; a cold RunPod worker
# downloads NOTHING at job time, and nothing is ever downloaded on
# Ron's phone or on the Muse VM.
#
# Upstream verified environment: Python 3.10, PyTorch 2.10.0 with the
# CUDA 13.0 wheel, ffmpeg + libsndfile1. Base image is the CUDA 13.0
# runtime so the driver-side libraries match that wheel.

FROM nvidia/cuda:13.0.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MULACOVER_CKPT=/opt/mulacover/ckpt \
    MULACOVER_WORK=/tmp/mulacover \
    MULACOVER_PYTHON=/opt/mulacover/.venv/bin/python \
    HF_HOME=/opt/hf-cache \
    PATH=/opt/mulacover/.venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-venv python3-pip \
        ffmpeg libsndfile1 git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# MuLaCover source, pinned to the commit current when this lane was built
# (adc31cf, main at 2026-12-17), installed per its README.
# ---------------------------------------------------------------------------
RUN git clone https://github.com/HeartMuLa/MuLaCover.git /opt/mulacover/src \
    && cd /opt/mulacover/src \
    && git checkout adc31cf7434ae0e8e3f0a221fd30500fd6853ffe \
    && python3.10 -m venv /opt/mulacover/.venv \
    && /opt/mulacover/.venv/bin/python -m pip install --upgrade pip \
    && /opt/mulacover/.venv/bin/python -m pip install \
        torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
        --index-url https://download.pytorch.org/whl/cu130 \
    && /opt/mulacover/.venv/bin/python -m pip install -e '/opt/mulacover/src[audio]' \
    && /opt/mulacover/.venv/bin/python -m pip install runpod huggingface_hub

# ---------------------------------------------------------------------------
# Bake the model weights into the image, here in the build, so no
# worker ever downloads them at job time.
# ---------------------------------------------------------------------------
COPY bake_models.py /opt/mulacover/bake_models.py
RUN /opt/mulacover/.venv/bin/python /opt/mulacover/bake_models.py

# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------
COPY handler.py /opt/mulacover/handler.py
WORKDIR /opt/mulacover
RUN env -u LD_LIBRARY_PATH /opt/mulacover/.venv/bin/python /opt/mulacover/handler.py --selftest

CMD ["/opt/mulacover/.venv/bin/python", "-u", "/opt/mulacover/handler.py"]
