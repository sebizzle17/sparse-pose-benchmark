FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive


RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    ca-certificates \
    curl \
    git \
    build-essential \
    python3.10 python3.10-venv python3-pip python3.10-dev \
    # X11 / OpenGL development headers
    libx11-dev libgl1-mesa-dev libglu1-mesa-dev \
    libxrandr-dev libxcursor-dev libxinerama-dev libxi-dev \
    libxxf86vm-dev libxext-dev mesa-common-dev && \
    rm -rf /var/lib/apt/lists/*

# Make python3.10 the default python and pip
RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

# aitviewer & friends
RUN apt-get update && apt-get install -y python3-pyqt5 python3-pyqt5.qtopengl
RUN python3 -m pip install aitviewer chumpy
RUN apt-get update && apt-get install -y xvfb ffmpeg

WORKDIR /workspace
