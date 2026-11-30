# Use Python as the base image
FROM python:3.10-slim

# Set work directory
WORKDIR /app

# Install system dependencies (ffmpeg for pydub WebM/Opus -> WAV conversion in transcribe)
RUN apt-get update && apt-get install -y \
    supervisor \
    gcc \
    python3-dev \
    curl \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better Docker layer caching
COPY requirements.txt .

# Install Python dependencies
# pip over TLS through our cloud egress: with OpenSSL 3.5 (current python:*-slim) the default
# post-quantum key share makes the ClientHello larger, and ~30% of handshakes to PyPI's CDN hang
# (pip read timeouts). Classic groups avoid it. Revert: drop the OPENSSL_CONF lines.
RUN printf 'openssl_conf=i\n[i]\nssl_conf=s\n[s]\nsystem_default=d\n[d]\nGroups=X25519:P-256:P-384\n' > /tmp/openssl-classic.cnf \
 && OPENSSL_CONF=/tmp/openssl-classic.cnf pip install --no-cache-dir -r requirements.txt \
 && rm /tmp/openssl-classic.cnf

# Commit being built, for the release stamp on chat traces:
# --build-arg GIT_SHA=$(git rev-parse HEAD). A mounted checkout's .git wins over it.
# Declared after the installs, so a new commit doesn't rebuild those layers.
ARG GIT_SHA
ENV GIT_SHA=${GIT_SHA}

# Copy application code
COPY . .

# Expose FastAPI port
EXPOSE 8000

# Start FastAPI (Kubernetes manages process lifecycle)
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port 8000 --workers ${AMUL_CHAT_BE_UVICORN_WORKERS:-1} --timeout-keep-alive 65 --timeout-graceful-shutdown 30 --backlog 2048"]