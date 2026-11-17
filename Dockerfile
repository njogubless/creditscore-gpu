# Build: plain Go toolchain (no CUDA needed; libcuda/libnvrtc are loaded at run time)
FROM golang:1.22-bookworm AS build
WORKDIR /src
COPY . .
RUN CGO_ENABLED=1 go build -trimpath -ldflags "-s -w" -o /out/creditscore ./cmd/creditscore \
 && /out/creditscore train --out /out/model.json

# Run: CUDA runtime image (includes NVRTC). Start with `docker run --gpus all ...`;
# without a GPU the service falls back to the CPU scorer.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
COPY --from=build /out/creditscore /out/model.json /app/
WORKDIR /app
EXPOSE 8080
ENTRYPOINT ["/app/creditscore", "serve", "--model", "/app/model.json", "--addr", ":8080"]
