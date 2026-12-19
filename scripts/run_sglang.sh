#!/usr/bin/env bash
# SGLang 加速版一键脚本（sglang 分支）
#
# 镜像：lmsysorg/sglang:v0.5.19-cu129（SGLang 最后一个 CUDA 12 镜像，带 MiniMax-H3 4090 消费卡配方）
# 适用：48GB 魔改 RTX 4090（Ada / CC 8.9）+ 驱动 570.133.07（CUDA 12.8 封顶）+ 94GB 内存
#
# 用法：
#   bash scripts/run_sglang.sh smoke     # 第 1 步：拉官方镜像 + 冒烟测试（检查 cu129 能否跑在 570 驱动上）
#   bash scripts/run_sglang.sh flags     # 第 2 步：确认 sglang serve 关键参数存在、comfy_kitchen 能加载
#   bash scripts/run_sglang.sh start     # 第 3 步：构建衍生镜像（补装 comfy-kitchen）+ 后台启动 SGLang 服务
#   bash scripts/run_sglang.sh logs      # 跟踪日志（等 /health 变 200 再请求）
#   bash scripts/run_sglang.sh status    # 容器状态 + /health 探测
#   bash scripts/run_sglang.sh stop      # 停止并删除容器
#   bash scripts/run_sglang.sh pull      # 只拉官方基础镜像
#
# 常用可调环境变量（都有默认值）：
#   MODEL_DIR=/data/MINIMAX-H3/models/MiniMax-H3   # 模型根目录（含 FL2VA/、Ref2VA/）
#   MEDIA_DIR=/data/MINIMAX-H3/media               # 参考素材目录（挂进容器 /data/minimax-h3 只读）
#   OUTPUT_DIR=./sglang_outputs                    # 输出目录（挂进容器 /outputs）
#   PORT=30010                                     # 宿主机端口（容器内固定 30010）
#   MODEL_VARIANT=ref2va                           # ref2va（Ref2VA 参考生视频）
#   QUANTIZATION=kitchen_int8                      # v0.5.19 的 INT8 ConvRot 名字；设为空字符串则不传（BF16 基线）
#   ATTN_BACKEND=fa                                # fa（保真）| sage_attn / sol_attn（近似，更快，需镜像里有依赖）
#   DIT_RESIDENT_LAYERS=4                          # DiT 常驻显存的层数：官方 24GB 卡用 0，48GB 卡可从 4 往上试
#   DIT_PREFETCH=1                                 # DiT 层预取数量
#   SKIP_BUILD=1                                   # 跳过构建，直接用官方镜像启动（没装 comfy-kitchen 时 kitchen_int8 会失败）
#   HF_HUB_OFFLINE=1                               # 默认不联网（模型文件都在本地；报缺文件时可设 0）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

BASE_IMAGE="${BASE_IMAGE:-lmsysorg/sglang:v0.5.19-cu129}"
IMAGE="${IMAGE:-h3-sglang:cu129-v0.5.19}"
CONTAINER="${CONTAINER:-h3-sglang}"
MODEL_DIR="${MODEL_DIR:-/data/MINIMAX-H3/models/MiniMax-H3}"
MEDIA_DIR="${MEDIA_DIR:-/data/MINIMAX-H3/media}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/sglang_outputs}"
PORT="${PORT:-30010}"
MODEL_VARIANT="${MODEL_VARIANT:-ref2va}"
QUANTIZATION="${QUANTIZATION-kitchen_int8}"
ATTN_BACKEND="${ATTN_BACKEND:-fa}"
DIT_PREFETCH="${DIT_PREFETCH:-1}"
DIT_RESIDENT_LAYERS="${DIT_RESIDENT_LAYERS:-4}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
COMFY_KITCHEN_VERSION="${COMFY_KITCHEN_VERSION:-0.2.32}"

log()  { printf '%s\n' "$*"; }
warn() { printf '[警告] %s\n' "$*" >&2; }
die()  { printf '[错误] %s\n' "$*" >&2; exit 1; }

ensure_docker() {
  command -v docker >/dev/null 2>&1 || die "没找到 docker。先装 Docker + NVIDIA Container Toolkit：
  curl -fsSL https://get.docker.com | bash -s docker --mirror Aliyun
  apt-get update && apt-get install -y nvidia-container-toolkit
  nvidia-ctk runtime configure --runtime=docker && systemctl restart docker"
  docker info >/dev/null 2>&1 || die "docker 守护进程连不上（没启动，或当前用户没权限）。试试 systemctl start docker 或用 root 执行。"
  if ! docker info 2>/dev/null | grep -qi nvidia; then
    warn "docker info 里没看到 nvidia runtime。确认已装 NVIDIA Container Toolkit 并执行过：nvidia-ctk runtime configure --runtime=docker && systemctl restart docker"
  fi
}

check_build_context() {
  [ -f "$ROOT/Dockerfile.sglang" ] || die "找不到 $ROOT/Dockerfile.sglang（要在 sglang 分支上）"
}

cmd_pull() {
  ensure_docker
  log "==> docker pull $BASE_IMAGE"
  docker pull "$BASE_IMAGE"
}

cmd_smoke() {
  ensure_docker
  log "==> 第 1 步：拉官方镜像 $BASE_IMAGE"
  docker pull "$BASE_IMAGE"

  log ""
  log "==> 冒烟测试：在容器里用 cu129 版 PyTorch 跑一次 CUDA matmul"
  log "    （验证 570.133.07 驱动能否带动 CUDA 12.9 运行时）"
  if ! docker run --rm --gpus all --ipc=host -i "$BASE_IMAGE" python - <<'PY'
import importlib.metadata as md

import torch

print("torch:", torch.__version__, "| torch.version.cuda:", torch.version.cuda)
avail = torch.cuda.is_available()
print("cuda available:", avail)
if not avail:
    raise SystemExit("CUDA 不可用")
p = torch.cuda.get_device_properties(0)
print(
    "gpu:", p.name,
    "| capability:", torch.cuda.get_device_capability(0),
    "| vram GiB:", round(p.total_memory / 2**30, 1),
)
x = torch.randn(2048, 2048, device="cuda")
y = x @ x
torch.cuda.synchronize()
print("matmul ok, sum =", round(float(y.sum()), 3))

try:
    print("sglang:", md.version("sglang"))
except Exception as e:  # noqa: BLE001
    print("sglang version unknown:", repr(e))

try:
    import comfy_kitchen  # noqa: F401

    print("comfy_kitchen: OK | torch.ops.comfy_kitchen.int8_linear =", hasattr(torch.ops.comfy_kitchen, "int8_linear"))
except Exception as e:  # noqa: BLE001
    print("comfy_kitchen: 未安装（正常，start 步骤会构建衍生镜像装上）:", repr(e))
PY
  then
    log ""
    die "冒烟测试失败。如果上面报 'CUDA driver version is insufficient for CUDA runtime version'，
说明 570 驱动带不动 cu129 运行时（CUDA 12.9 官方最低驱动是 575 系列）→ 这条 SGLang 路线在你的机器上走不通，
退回 main 分支的 diffusers 方案（git checkout main && SKIP_INSTALL=1 bash scripts/run_local.sh）。"
  fi
  log ""
  log "[通过] cu129 运行时可以在本机跑 CUDA。下一步：bash scripts/run_sglang.sh flags"
}

cmd_flags() {
  ensure_docker
  local check_image="$BASE_IMAGE"
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    check_image="$IMAGE"
  fi

  log "==> 检查 comfy_kitchen（4090 / CC 8.9 上 kitchen_int8 需要它）——镜像：$check_image"
  docker run --rm --gpus all -i "$check_image" python - <<'PY' || true
import torch

try:
    import comfy_kitchen

    print("comfy_kitchen:", getattr(comfy_kitchen, "__version__", "OK"))
    print("torch.ops.comfy_kitchen.int8_linear:", hasattr(torch.ops.comfy_kitchen, "int8_linear"))
except Exception as e:  # noqa: BLE001
    print("[缺] comfy_kitchen 不可用：", repr(e))
    print("     没关系：bash scripts/run_sglang.sh start 会构建衍生镜像自动补装（不要用 SKIP_BUILD=1）")
PY

  log ""
  log "==> 检查 sglang serve --help 里的 H3 关键参数——镜像：$check_image"
  local help
  help="$(docker run --rm "$check_image" sglang serve --help 2>&1 || true)"
  local missing=0
  for f in \
    --model-variant \
    --quantization \
    --attention-backend \
    --performance-mode \
    --layerwise-offload-components \
    --dit-offload-prefetch-size \
    --dit-layerwise-resident-layers \
    --enable-torch-compile; do
    if printf '%s' "$help" | grep -q -- "$f"; then
      log "  [OK] $f"
    else
      log "  [缺] $f"
      missing=1
    fi
  done
  if [ "$missing" = "0" ]; then
    log ""
    log "[通过] 镜像参数齐全，v0.5.19 的 H3 配方可用。下一步：bash scripts/run_sglang.sh start"
  else
    log ""
    warn "有参数没匹配到，确认基础镜像是不是 $BASE_IMAGE（v0.5.19-cu129）。"
  fi
}

cmd_start() {
  ensure_docker
  check_build_context

  [ -d "$MODEL_DIR" ] || die "模型目录不存在：$MODEL_DIR（用 MODEL_DIR=/path 指定）"
  if [ "$MODEL_VARIANT" = "ref2va" ] && [ ! -d "$MODEL_DIR/Ref2VA" ]; then
    warn "模型目录下没看到 Ref2VA/ 子目录：$MODEL_DIR/Ref2VA。SGLang 的 --model-path 要指向仓库根目录（含 FL2VA/、Ref2VA/）"
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    log "==> GPU：$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
  fi
  if [ -r /proc/meminfo ]; then
    local avail_kb avail_gb
    avail_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
    if [ "${avail_kb:-0}" -gt 0 ]; then
      avail_gb=$(( avail_kb / 1024 / 1024 ))
      log "==> 当前可用内存：约 ${avail_gb} GB（总量约 $(awk '/^MemTotal:/ {printf "%d", $2/1024/1024}' /proc/meminfo) GB）"
      if [ "$avail_gb" -lt 80 ]; then
        warn "可用内存不到 80GB。SGLang 权重从磁盘流式读入 + host 缓存，官方消费卡调优按 ~96GB 主机内存设计；
       如果 main 分支的 diffusers 服务（约 75GB 内存）还开着，先停掉：pkill -f 'uvicorn app.server:app' || true"
      fi
    fi
  fi

  local run_image="$IMAGE"
  if [ "${SKIP_BUILD:-0}" = "1" ]; then
    run_image="$BASE_IMAGE"
    warn "SKIP_BUILD=1：直接用官方镜像 $BASE_IMAGE。如果它没带 comfy-kitchen，kitchen_int8 会报缺包。"
  else
    log "==> 构建衍生镜像 $IMAGE（基于 $BASE_IMAGE，补装 comfy-kitchen==$COMFY_KITCHEN_VERSION）"
    docker build -f "$ROOT/Dockerfile.sglang" \
      --build-arg "BASE_IMAGE=$BASE_IMAGE" \
      --build-arg "COMFY_KITCHEN_VERSION=$COMFY_KITCHEN_VERSION" \
      -t "$IMAGE" "$ROOT"
  fi

  mkdir -p "$MEDIA_DIR" "$OUTPUT_DIR"

  log "==> 清理旧容器（如果有）：$CONTAINER"
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

  local args=(
    serve
    --model-path /models/MiniMax-H3
    --model-variant "$MODEL_VARIANT"
  )
  if [ -n "$QUANTIZATION" ]; then
    args+=(--quantization "$QUANTIZATION")
  else
    log "[提示] QUANTIZATION 为空：不传 --quantization，走 BF16 基线（更慢、更吃内存）"
  fi
  if [ -n "$ATTN_BACKEND" ]; then
    args+=(--attention-backend "$ATTN_BACKEND")
  fi
  args+=(
    --performance-mode memory
    --layerwise-offload-components dit,text_encoder
    --dit-offload-prefetch-size "$DIT_PREFETCH"
    --dit-layerwise-resident-layers "$DIT_RESIDENT_LAYERS"
    --enable-torch-compile false
    --host 0.0.0.0
    --port 30010
  )

  log "==> 启动容器 $CONTAINER（端口 ${PORT} -> 30010）"
  log "    模型：$MODEL_DIR -> /models/MiniMax-H3（只读）"
  log "    素材：$MEDIA_DIR -> /data/minimax-h3（只读）"
  log "    参数：variant=$MODEL_VARIANT quantization=${QUANTIZATION:-<不传>} attn=$ATTN_BACKEND resident_layers=$DIT_RESIDENT_LAYERS prefetch=$DIT_PREFETCH"
  docker run -d \
    --name "$CONTAINER" \
    --restart unless-stopped \
    --gpus all \
    --ipc=host \
    --shm-size=32g \
    -p "${PORT}:30010" \
    -e "HF_HUB_OFFLINE=${HF_HUB_OFFLINE}" \
    -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \
    -e "PYTHONUNBUFFERED=1" \
    -v "$MODEL_DIR:/models/MiniMax-H3:ro" \
    -v "$MEDIA_DIR:/data/minimax-h3:ro" \
    -v "$OUTPUT_DIR:/outputs" \
    "$run_image" \
    sglang "${args[@]}" >/dev/null

  log ""
  log "[已启动] 容器名：$CONTAINER"
  log "  看日志（首次加载要读上百 GB 权重 + 预热，耐心等）：bash scripts/run_sglang.sh logs"
  log "  等就绪后（/health 返回 200）再生成：python3 scripts/sglang_ref2va.py --help"
  log "  外网地址：http://<服务器IP>:${PORT}/v1/videos（注意安全组 / 防火墙放行 TCP ${PORT}）"
}

cmd_logs() {
  ensure_docker
  docker logs -f --tail 200 "$CONTAINER"
}

cmd_status() {
  ensure_docker
  docker ps -a --filter "name=^/${CONTAINER}$" --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
  log ""
  local url="http://127.0.0.1:${PORT}/health"
  if command -v curl >/dev/null 2>&1; then
    printf 'GET %s -> ' "$url"
    curl -sS -m 5 -w ' (HTTP %{http_code})\n' "$url" || true
    log "提示：加载/预热阶段 /health 返回 503；返回 200 且 body 是 {\"status\":\"ok\"} 才算就绪。"
  else
    log "没有 curl，跳过 /health 探测，可手动访问：$url"
  fi
}

cmd_stop() {
  ensure_docker
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  log "[已停止] 容器 $CONTAINER 已删除（镜像和模型文件不受影响）"
}

cmd_help() {
  sed -n '2,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

case "${1:-help}" in
  smoke)  cmd_smoke ;;
  flags)  cmd_flags ;;
  start)  cmd_start ;;
  logs)   cmd_logs ;;
  status) cmd_status ;;
  stop)   cmd_stop ;;
  pull)   cmd_pull ;;
  help|-h|--help) cmd_help ;;
  *)
    printf '[错误] 未知子命令：%s\n\n' "$1" >&2
    cmd_help
    exit 1
    ;;
esac