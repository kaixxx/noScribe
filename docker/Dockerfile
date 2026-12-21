# syntax=docker/dockerfile:1

# CLI and CUDA inference server images. Build from the repository root:
#
#   docker build -f docker/Dockerfile -t noscribe .
#   docker build -f docker/Dockerfile --build-arg TORCH_VARIANT=cu128 -t noscribe:cuda .
#   docker build -f docker/Dockerfile --target server --build-arg TORCH_VARIANT=cu128 -t noscribe-server:0.8.0-r1-cuda .
#
# The Dockerfile in the repository root is unrelated: it is the build
# environment for the Linux binary, used by generate_linux_binary.sh.

ARG PYTHON_VERSION=3.12
ARG DEBIAN_RELEASE=bookworm

# ---------------------------------------------------------------------------
# Stage 1: download the Cohere and Silero models (pinned revision + sha256)
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_RELEASE} AS models

COPY noScribe/asr_assets.py /noScribe/asr_assets.py
RUN python /noScribe/asr_assets.py
COPY models/ /models/

# ---------------------------------------------------------------------------
# Stage 2: system packages and Python dependencies
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_RELEASE} AS deps

ARG TORCH_VERSION=2.8.0
# PyTorch wheel variant: "cpu" (default) or the CUDA 12.8 build "cu128" (the
# `cuda` flavor). It selects the PyTorch package index and the lock file:
# docker/requirements.lock for cpu, docker/requirements-<variant>.lock otherwise.
ARG TORCH_VARIANT=cpu
# USE_LOCK=0 ignores the lock file and resolves fresh versions; only
# docker/update-lock.sh uses that, to regenerate the lock file.
ARG USE_LOCK=1

# libtk8.6: noScribe always imports tkinter/customtkinter, even headless.
# fonts-symbola: only for the optional GUI mode; provides the folder icon
# (U+1F4C2) on the file buttons, which DejaVu lacks.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libtk8.6 ffmpeg fonts-symbola \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

# PyTorch from its own index first (TORCH_VARIANT), then requirements_linux.txt
# (minus PyInstaller and the standalone API server). The CUDA wheels bring cuBLAS and cuDNN as pip packages,
# so no CUDA base image is needed.
# Versions come from three constraint sources:
#   - TORCH_VERSION, so pip cannot swap in a torch build from PyPI
#   - docker/constraints.txt, hand-maintained pins with a reason each
#   - the lock file, the full package set of the last tested image
# The final check fails the build when the installed set no longer matches
# the lock, e.g. after requirements_linux.txt changed. It strips CRs, since a
# Windows checkout with core.autocrlf may hold the lock file with CRLF.
COPY environments/requirements_linux.txt /tmp/pip/requirements.txt
COPY docker/constraints.txt docker/requirements*.lock /tmp/pip/
RUN set -eu; cd /tmp/pip; \
    lock=requirements.lock; \
    [ "${TORCH_VARIANT}" = cpu ] || lock="requirements-${TORCH_VARIANT}.lock"; \
    echo "torch==${TORCH_VERSION}" >> constraints.txt; \
    if [ "${USE_LOCK}" = 1 ]; then \
      [ -f "$lock" ] || { echo "ERROR: no docker/$lock; run docker/update-lock.sh ${TORCH_VARIANT}" >&2; exit 1; }; \
      cat "$lock" >> constraints.txt; \
    fi; \
    pip install --index-url "https://download.pytorch.org/whl/${TORCH_VARIANT}" --extra-index-url https://pypi.org/simple -c constraints.txt \
        "torch==${TORCH_VERSION}"; \
    grep -viE '^[[:space:]]*(pyinstaller|fastapi|python-multipart|uvicorn)([<>=!~[:space:]]|$)' requirements.txt > requirements-docker.txt; \
    if [ "${TORCH_VARIANT}" = cu128 ]; then \
      pip install --no-deps "https://github.com/CrispStrobe/CrispASR/releases/download/v0.8.60/crispasr-0.8.60%2Bcuda-py3-none-manylinux_2_35_x86_64.whl#sha256=8ac3d37c928c786b0705bd312ca61c2c23d8ca02c1a416beae9d3f126100d0f2"; \
    fi; \
    pip install -r requirements-docker.txt -c constraints.txt; \
    if [ "${USE_LOCK}" = 1 ]; then \
      normalize() { tr -d '\r' | awk -F '==' '!/^#/ && NF == 2 {gsub(/[-_.]+/,"-",$1); print tolower($1) "==" $2}' | LC_ALL=C sort; }; \
      pip list --format=freeze | grep -v '^pip==' | normalize > installed.txt; \
      normalize < "$lock" | diff -u - installed.txt \
        || { echo "ERROR: installed packages differ from docker/$lock; run docker/update-lock.sh ${TORCH_VARIANT}" >&2; exit 1; }; \
    fi; \
    rm -rf /tmp/pip

# ---------------------------------------------------------------------------
# Stage 3: runtime
# ---------------------------------------------------------------------------
FROM deps AS runtime

# Local ./models is excluded via Dockerfile.dockerignore, so the models downloaded
# above are the ones in the image.
COPY . /opt/noscribe/
RUN cd /opt/noscribe && python -m noScribe.plugins.local_nemotron.assets
COPY --from=models /models /opt/noscribe/models

# Run as an unprivileged user. /config and $HOME are world-writable and HOME
# is set explicitly, so `docker run --user $(id -u):$(id -g)` works as well
# (customtkinter copies its fonts to ~/.fonts on start).
RUN useradd --create-home --uid 1000 noscribe \
 && mkdir -p /config /data \
 && chmod 1777 /config /home/noscribe \
 && chown noscribe:noscribe /data

# PYTHONPATH: noScribe locates its resources (models, trans, img,
# prompts) as top-level packages, and the working directory is /data.
# PYTHONSAFEPATH: keeps `python -m` from putting that working directory, the
# user's mounted folder, in front of it on sys.path.
ENV PYTHONPATH=/opt/noscribe \
    PYTHONSAFEPATH=1 \
    HOME=/home/noscribe \
    XDG_CONFIG_HOME=/config \
    XDG_CACHE_HOME=/tmp/.cache \
    HF_HUB_OFFLINE=1

# ---------------------------------------------------------------------------
# Target: CUDA inference server
# ---------------------------------------------------------------------------
FROM runtime AS server

ARG TORCH_VARIANT
ARG USE_LOCK
# Native CUDA libraries must be discoverable without importing PyTorch.
RUN set -eu; \
    [ "$TORCH_VARIANT" = cu128 ] && [ "$USE_LOCK" = 1 ] \
      || { echo "ERROR: the server target requires TORCH_VARIANT=cu128 and USE_LOCK=1" >&2; exit 1; }; \
    grep -iE '^[[:space:]]*(fastapi|python-multipart|uvicorn)([<>=!~[:space:]]|$)' \
        /opt/noscribe/environments/requirements_linux.txt > /tmp/server-requirements.txt; \
    pip install --only-binary=:all: --no-deps \
        -c /opt/noscribe/docker/requirements-cu128.lock \
        -r /opt/noscribe/docker/requirements-server.lock -r /tmp/server-requirements.txt; \
    pip check; \
    rm /tmp/server-requirements.txt; \
    for libdir in /usr/local/lib/python*/site-packages/nvidia/*/lib; do \
      printf '%s\n' "$libdir"; \
    done > /etc/ld.so.conf.d/noscribe-cuda.conf; \
    ldconfig; \
    install -d -m 0700 -o noscribe -g noscribe /var/log/noscribe

USER noscribe
WORKDIR /opt/noscribe
ENTRYPOINT ["python", "-m", "noScribe.server"]
CMD ["--config", "/etc/noscribe/server.yml"]

# ---------------------------------------------------------------------------
# Default target: headless CLI
# ---------------------------------------------------------------------------
FROM runtime AS cli

COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/docker-entrypoint.sh
USER noscribe
WORKDIR /data

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["--help"]
