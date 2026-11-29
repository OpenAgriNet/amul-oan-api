# Supervisor-based Dockerfile for non-Kubernetes deployments
# Use: docker build -f supervisor.Dockerfile -t amul-oan-api:supervisor .

FROM python:3.10-slim

WORKDIR /app

# Install system dependencies including supervisor
RUN apt-get update && apt-get install -y \
    supervisor \
    gcc \
    python3-dev \
    curl \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# pip over TLS through our cloud egress: with OpenSSL 3.5 (current python:*-slim) the default
# post-quantum key share makes the ClientHello larger, and ~30% of handshakes to PyPI's CDN hang
# (pip read timeouts). Classic groups avoid it. Revert: drop the OPENSSL_CONF lines.
RUN printf 'openssl_conf=i\n[i]\nssl_conf=s\n[s]\nsystem_default=d\n[d]\nGroups=X25519:P-256:P-384\n' > /tmp/openssl-classic.cnf \
 && OPENSSL_CONF=/tmp/openssl-classic.cnf pip install --no-cache-dir -r requirements.txt \
 && rm /tmp/openssl-classic.cnf

COPY . .

# Create logs directory for supervisord
RUN mkdir -p /app/logs

# Copy supervisor configuration
COPY supervisord.conf /etc/supervisor/conf.d/supervisord.conf

EXPOSE 8000

# Start supervisor to manage processes
CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/conf.d/supervisord.conf"]
