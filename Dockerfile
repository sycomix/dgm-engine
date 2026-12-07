# DGM Engine - Multi-stage Dockerfile
# ============================
# Build: docker build -t darwin-godel-machine:latest .
# Run:   docker run --rm -p 8080:8080 darwin-godel-machine:latest
#
# The Tensor Engine dependency is a git submodule. Check it out before building:
#   git clone <repo>
#   cd dgm-engine && git submodule update --init
# (Not --recursive: Tensor Engine has model submodules DGM does not need.)
# ============================

# ------------------------------------------------------------------
# Stage 1: Build the DGM Engine PyO3 extension (and Tensor Engine with it)
# ------------------------------------------------------------------
FROM python:3.11 AS rust-builder

# Install Rust toolchain and build dependencies.
# patchelf is required by maturin to fix RPATHs in the built .so.
# libopenblas-dev is needed because the openblas feature links the system BLAS.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl gcc g++ pkg-config patchelf libopenblas-dev libopenblas0-pthread libgfortran5 libssl-dev libc6-dev \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y \
    && . $HOME/.cargo/env \
    && rustup install stable \
    && pip install --no-cache-dir "maturin>=1.11,<2.0"

WORKDIR /build/dgm_engine

# Copy the Rust workspace and the pinned Tensor Engine submodule.
COPY rust/ ./rust/
COPY tensor-engine/ ./tensor-engine/

# Copy Python project files.
COPY pyproject.toml ./pyproject.toml
COPY main.py ./main.py
COPY src/ ./src/

# Build the wheel in release mode. maturin compiles the tensor_engine
# dependency with exactly the features selected in rust/Cargo.toml, so no
# separate `--all-features` build is needed (or wanted).
RUN . $HOME/.cargo/env && \
    maturin build --release -i python3.11 --features openblas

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
COPY --from=rust-builder /build/dgm_engine/main.py ./main.py

# Install the wheel
RUN pip install --no-cache-dir /tmp/wheels/*.whl && \
    rm -rf /tmp/wheels

ENV PYTHONUNBUFFERED=1 \
    RUST_LOG=info \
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
