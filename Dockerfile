# syntax=docker/dockerfile:1
# freeToken-rs OpenAI-compatible server.
#
#   CPU (any x86-64; AVX2 / AVX-512 VNNI picked at runtime):
#     docker build --target cpu  -t freetoken-rs:cpu .
#   NVIDIA GPU (adds the CUDA MoE-offload engine):
#     docker build --target cuda -t freetoken-rs:cuda .
#
# Binaries are built for generic x86-64 with runtime ISA dispatch, so one
# image runs on Xeon (Skylake..Granite Rapids), EPYC and desktop parts.

ARG RUST_VERSION=1.94
ARG CUDA_VERSION=12.4.1

# ---------------------------------------------------------------- CPU build
FROM rust:${RUST_VERSION}-bookworm AS build-cpu
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release -p ft-serve \
 && cp target/release/ft-serve /ft-serve && strip /ft-serve

FROM debian:bookworm-slim AS cpu
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl tini \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -r -u 10001 -m -d /home/ft ft && mkdir -p /models && chown ft /models
COPY --from=build-cpu /ft-serve /usr/local/bin/ft-serve
COPY deploy/entrypoint.sh /usr/local/bin/entrypoint.sh
USER ft
ENV FT_PORT=8000 FT_HOST=0.0.0.0 FT_BATCH=8 FT_CTX=8192
EXPOSE 8000
VOLUME ["/models"]
HEALTHCHECK --interval=15s --timeout=3s --start-period=300s CMD curl -fs http://127.0.0.1:${FT_PORT}/health || exit 1
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]

# --------------------------------------------------------------- CUDA build
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04 AS build-cuda
ARG RUST_VERSION
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates build-essential pkg-config \
 && rm -rf /var/lib/apt/lists/* \
 && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain ${RUST_VERSION}
ENV PATH=/root/.cargo/bin:${PATH}
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release -p ft-serve --features cuda \
 && cp target/release/ft-serve /ft-serve && strip /ft-serve

FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu22.04 AS cuda
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl tini \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -r -u 10001 -m -d /home/ft ft && mkdir -p /models && chown ft /models
COPY --from=build-cuda /ft-serve /usr/local/bin/ft-serve
COPY deploy/entrypoint.sh /usr/local/bin/entrypoint.sh
USER ft
ENV FT_PORT=8000 FT_HOST=0.0.0.0 FT_BATCH=8 FT_CTX=8192 NVIDIA_DRIVER_CAPABILITIES=compute,utility
EXPOSE 8000
VOLUME ["/models"]
HEALTHCHECK --interval=15s --timeout=3s --start-period=300s CMD curl -fs http://127.0.0.1:${FT_PORT}/health || exit 1
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
