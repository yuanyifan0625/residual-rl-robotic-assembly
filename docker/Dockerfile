FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PIP_DEFAULT_TIMEOUT=120
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential linux-libc-dev git ca-certificates \
    libgl1 libegl1 libgles2 libglvnd0 libopengl0 libglx0 libglfw3 \
    libglib2.0-0 libxrender1 libsm6 libxext6 libx11-6 libxkbcommon0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements/training.txt /opt/requirements/
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r /opt/requirements/training.txt

COPY requirements/base.txt requirements/lock.txt /opt/requirements/
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r /opt/requirements/base.txt -r /opt/requirements/lock.txt \
    && python -m pip check

ENV RLKIT_COMMIT=ac45a9db24b89d97369bef302487273bcc3e3d84
RUN git init -q /opt/rlkit && cd /opt/rlkit \
    && git fetch --depth=1 https://github.com/rail-berkeley/rlkit.git "$RLKIT_COMMIT" \
    && git checkout --detach FETCH_HEAD && git rev-parse HEAD > /opt/rlkit.sha \
    && test "$(cat /opt/rlkit.sha)" = "$RLKIT_COMMIT" && rm -rf .git

ARG HOST_UID=1000
ARG HOST_GID=1000
RUN groupadd --gid "$HOST_GID" researcher \
    && useradd --create-home --uid "$HOST_UID" --gid "$HOST_GID" researcher
ENV PYTHONPATH=/opt/rlkit:/workspace/src HOME=/home/researcher
WORKDIR /workspace
USER researcher
CMD ["bash"]
