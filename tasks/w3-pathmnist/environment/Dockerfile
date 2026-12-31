FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
RUN apt-get update && apt-get install -y --no-install-recommends tmux asciinema && apt-get clean && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir Pillow==13.0.0
WORKDIR /app
COPY inputs/ /app/inputs/
