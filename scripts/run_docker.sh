#!/usr/bin/env bash
# 不用 docker compose 时的一键脚本：构建镜像并启动容器
set -euo pipefail

cd "$(dirname "$0")/.."

IMAGE="${IMAGE:-h3-diffusers:cu128}"
PORT="${PORT:-8000}"
LOAD_MODE="${LOAD_MODE:-int8}"          # int8（默认，48GB 卡）| bf16（80GB 卡）
HOST_MODEL_DIR="${HOST_MODEL_DIR:-/data/MINIMAX-H3/models/MiniMax-H3}"
HOST_OUTPUT_DIR="${HOST_OUTPUT_DIR:-$(pwd)/outputs}"
mkdir -p "$HOST_OUTPUT_DIR"
HOST_OUTPUT_DIR="$(cd "$HOST_OUTPUT_DIR" && pwd)"

echo "==> docker build $IMAGE"
docker build -t "$IMAGE" .

docker rm -f h3-ref2va >/dev/null 2>&1 || true

echo "==> docker run (port $PORT, load_mode $LOAD_MODE)"
docker run -d --name h3-ref2va \
  --gpus all --ipc=host --shm-size=16g \
  -p "${PORT}:8000" \
  -v "${HOST_MODEL_DIR}:/models/MiniMax-H3:ro" \
  -v "${HOST_OUTPUT_DIR}:/app/outputs" \
  -e MODEL_PATH=/models/MiniMax-H3 \
  -e LOAD_MODE="$LOAD_MODE" \
  -e MAX_JOBS="${MAX_JOBS:-8}" \
  -e OUTPUT_DIR=/app/outputs \
  -e OUTPUT_TTL_HOURS="${OUTPUT_TTL_HOURS:-168}" \
  -e PUBLIC_BASE_URL="${PUBLIC_BASE_URL:-}" \
  -e HF_HUB_OFFLINE=1 \
  "$IMAGE"

echo "==> 启动完成，查看日志：docker logs -f h3-ref2va"
