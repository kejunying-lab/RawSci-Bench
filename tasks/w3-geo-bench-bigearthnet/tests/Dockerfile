FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
WORKDIR /app
COPY requirements.txt /tmp/
RUN if [ "$(uname -m)" = x86_64 ]; then pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu; fi
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY . /tests/
