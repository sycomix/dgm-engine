# DGM Engine - Multi-stage Dockerfile
# ============================
# Build: docker build -t darwin-godel-machine:latest .
# Run:   docker run --gpus all -p 8080:8080 darwin-godel-machine:latest
# ============================

# ------------------------------------------------------------------
# Stage 1: Build Rust Tensor-Engine + DGM Engine PyO3 bindings
FROM python:3.11-slim AS rust-builder

# Install Rust toolchain and build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl gcc pkg-config libopenblas-dev libssl-dev \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y \
    && source $HOME/.cargo/env \
    && rustup install stable \
    && pip install --no-cache-dir maturin

WORKDIR /build/dgm_engine

# Copy Rust workspace first (leverages Docker cache better)
COPY rust/ ./rust/
COPY tensor-engine/ ./tensor-engine/

# Build the Rust libraries in release mode
RUN source $HOME/.cargo/env && \
    cd tensor-engine && cargo build --release && \
    cd ../rust && cargo build --release --all-features

# Copy Python project files and build maturin wheel
COPY pyproject.toml ./pyproject.toml
COPY src/ ./src/
COPY models/ ./models/

RUN source $HOME/.cargo/env && \
    maturin develop --release

# ------------------------------------------------------------------
# Stage 2: Runtime image (minimal)
# ---------------------------------------------------------------------------

FROM python:3.11-slim AS runtime

LABEL maintainer="sycomix" \
      description="Darwin Gödel Machine Engine - Self-improving coding agent with wavefunction-driven state" \
      org.opencontainers.image.source="https://github.com/sycomix/dgm-engine"

# Install only runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopenblas0-pthread libblas3 \
    libssl3t64 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --upgrade pip

WORKDIR /app

# Copy only the compiled wheels and runtime artifacts
COPY --from=rust-builder /build/dgm_engine/src/ ./src/
COPY --from=rust-builder /build/dm_engine/models/ ./models/
COPY --from=rust-builder /build/dmg_engine/data/ ./data/

# Copy maturin-built wheels into site-packages using RUN + cp (COPY doesn't support multi-line continuation)
RUN mkdir -p /usr/local/lib/python3.11/site-packages/ && \
    cp -r /root/.local/share/maturin/* /usr/local/lib/python3.11/site-packages/ 2>/dev/null || true

ENV PYTHONUNBUFFERED=1 \
    RUST_LOG=info \
    DGM_MODEL_PATH=/app/models/default.safetensors \
    DGM_SERVER_PORT=8080 \
    OMP_NUM_THREADS=4

# Create non-root user for security
RUN useradd -m -u 1000 dgmuser && chown -R dgmuser:dgmuser /app
USER dgmuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Entrypoint
ENTRYPOINT ["python", "-m", "dgm_engine.main"]
CMD ["--help"]
