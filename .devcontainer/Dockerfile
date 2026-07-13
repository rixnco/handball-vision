FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        wget \
        git \
        git-lfs \
        sudo \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
        ffmpeg \
        build-essential \
        cmake \
        ninja-build \
        pkg-config \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libgomp1 \
        libegl1 \
        libglx0 \
    && rm -rf /var/lib/apt/lists/*

RUN echo "ubuntu ALL=(root) NOPASSWD:ALL" \
        > /etc/sudoers.d/ubuntu \
    && chmod 0440 /etc/sudoers.d/ubuntu

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install \
        --upgrade \
        pip \
        setuptools \
        wheel

RUN /opt/venv/bin/python -m pip install \
        torch \
        torchvision \
        --index-url https://download.pytorch.org/whl/cu132

COPY requirements.txt /tmp/requirements.txt

RUN /opt/venv/bin/python -m pip install \
        --requirement /tmp/requirements.txt \
    && rm /tmp/requirements.txt

RUN mkdir -p \
        /home/ubuntu/.cache/pip \
        /home/ubuntu/.cache/torch \
        /home/ubuntu/.config/Ultralytics \
        /workspaces \
    && chown -R ubuntu:ubuntu \
        /home/ubuntu \
        /opt/venv \
        /workspaces

USER ubuntu

WORKDIR /workspaces
