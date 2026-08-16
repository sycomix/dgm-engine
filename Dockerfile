# DGM Engine - Multi-stage Dockerfile
# ============================
# Build: docker build -t darwin-godel-machine:latest .
# Run:   docker run --gpus all -p 8080:8080 darwin-godel-machine:latest
# ============================

# ------------------------------------------------------------------
# Stage 1: Build Rust Tensor-Engine + DGM Engine PyO3 bindings
FROM python:3.11 AS rust-builder

# Install Rust toolchain and build dependencies
# Note: Using python:3.11 (not slim) to ensure full C standard library is available
# patchelf is required by maturin to fix RPATHs in the built .so (OpenBLAS/gfortran)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl gcc g++ pkg-config patchelf libopenblas-dev libopenblas0-pthread libgfortran5 libssl-dev libc6-dev \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y \
    && . $HOME/.cargo/env \
    && rustup install stable \
    && pip install --no-cache-dir maturin

WORKDIR /build/dgm_engine

# Copy Rust workspace first (leverages Docker cache better)
COPY rust/ ./rust/
COPY tensor-engine/ ./tensor-engine/

# Build the Rust libraries in release mode
RUN . $HOME/.cargo/env && \
    cd tensor-engine && cargo build --all-features --release && \
    cd ../rust && cargo build --release --all-features

# Copy Python project files and build maturin wheel
COPY pyproject.toml ./pyproject.toml
COPY main.py ./main.py
COPY src/ ./src/
COPY models/ ./models/

# Build the wheel (maturin develop requires a virtualenv, so we use build + pip install)
RUN . $HOME/.cargo/env && \
    maturin build --release -i python3.11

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

# Copy the built wheel and runtime artifacts
# maturin places the wheel in <manifest-dir>/target/wheels/ (manifest is rust/Cargo.toml)
COPY --from=rust-builder /build/dgm_engine/rust/target/wheels/ /tmp/wheels/
COPY --from=rust-builder /build/dgm_engine/src/ ./src/
COPY --from=rust-builder /build/dgm_engine/models/ ./models/
COPY --from=rust-builder /build/dgm_engine/main.py ./main.py

# Install the wheel
RUN pip install --no-cache-dir /tmp/wheels/*.whl && \
    rm -rf /tmp/wheels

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
ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
