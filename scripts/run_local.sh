#!/usr/bin/env bash
# 不经过 Docker，直接在宿主机上用 uv 虚拟环境启动 MiniMax-H3 Ref2VA 服务。
#
# 用法：
#   bash scripts/run_local.sh                 首次自动装依赖（uv + .venv），然后启动服务
#   bash scripts/run_local.sh --install-only  只装依赖，不启动
#   SKIP_INSTALL=1 bash scripts/run_local.sh  跳过安装，直接启动
#   LOAD_MODE=int8 PORT=8000 bash scripts/run_local.sh
#
# 安装阶段做的事：
#   1) 没有 uv 就 pip install uv（清华镜像）
#   2) 用 Python >= 3.11 建仓库根目录下的 .venv（系统只有 3.10 时，由 uv 自动下载 Python 3.12）
#   3) uv pip install --torch-backend=cu128 torch torchvision（PyTorch 官方 cu128 源）
#   4) uv pip install -r requirements.txt（清华镜像）
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"
STAMP="$VENV/.deps_installed"

INSTALL_ONLY=0
case "${1:-}" in
  --install-only) INSTALL_ONLY=1 ;;
  -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
esac

export MODEL_PATH="${MODEL_PATH:-/data/MINIMAX-H3/models/MiniMax-H3}"
export LOAD_MODE="${LOAD_MODE:-int8}"
export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8000}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"          # 权重下全后离线加载，不联网
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

# ---------- 启动前自检（只提示，不中断） ----------
echo "==> 环境自检"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/    GPU: /'
else
  echo "    [警告] 没找到 nvidia-smi：NVIDIA 驱动没装好，启动后 torch.cuda 不可用" >&2
fi
if [ -r /proc/meminfo ]; then
  mem_gb="$(awk '/^MemTotal:/{printf "%d", $2/1024/1024}' /proc/meminfo)"
  echo "    内存: ${mem_gb} GB"
  if [ "$mem_gb" -lt 96 ]; then
    echo "    [警告] int8 模式权重常驻 host 内存约 75GB，官方建议内存 >= 96GB，内存不够可能被 OOM kill" >&2
  fi
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "    [提示] 没装 ffmpeg（apt-get install -y ffmpeg）；一般用不到，encode_video 走 PyAV" >&2
fi
for d in modular_model_index.json transformer_ref text_encoder vae audio_vae; do
  if [ ! -e "$MODEL_PATH/$d" ]; then
    echo "    [警告] 缺 $MODEL_PATH/$d：diffusers 组件可能还没下完（先跑 scripts/prepare_model_diffusers.sh）" >&2
  fi
done

# ---------- 安装依赖 ----------
if [ "$INSTALL_ONLY" = "1" ] || { [ "${SKIP_INSTALL:-0}" != "1" ] && [ ! -f "$STAMP" ]; }; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "==> 没装 uv，用清华镜像安装：pip install uv"
    python3 -m pip install -i "$UV_DEFAULT_INDEX" --break-system-packages uv \
      || python3 -m pip install -i "$UV_DEFAULT_INDEX" --user uv \
      || { echo "uv 安装失败：请先手动 pip install uv 后重试" >&2; exit 1; }
    export PATH="$(python3 -m site --user-base)/bin:$HOME/.local/bin:$PATH"
  fi
  command -v uv >/dev/null 2>&1 || { echo "找不到 uv，请先安装：pip install -i $UV_DEFAULT_INDEX uv" >&2; exit 1; }

  if [ ! -x "$PY" ]; then
    if [ -z "${PYTHON_BIN:-}" ]; then
      for c in python3.13 python3.12 python3.11; do
        if command -v "$c" >/dev/null 2>&1; then PYTHON_BIN="$(command -v "$c")"; break; fi
      done
    fi
    if [ -z "${PYTHON_BIN:-}" ]; then
      echo "==> 系统 Python 是 $(python3 -V 2>&1 | awk '{print $2}')，diffusers>=0.43 需要 Python >= 3.11"
      echo "    用 uv 下载 Python 3.12（python-build-standalone，走 GitHub，慢的话见 README 说明）"
      uv python install 3.12
      PYTHON_BIN="$(uv python find 3.12)"
    fi
    "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' \
      || { echo "PYTHON_BIN=$PYTHON_BIN 低于 3.11，diffusers>=0.43 / transformers 5 装不上，请换 3.11+ 的解释器" >&2; exit 1; }
    echo "==> 创建虚拟环境 $VENV（Python: $("$PYTHON_BIN" -V 2>&1)）"
    UV_PYTHON_DOWNLOADS=never uv venv --python "$PYTHON_BIN" "$VENV"
  fi

  echo "==> 安装 PyTorch（cu128）：uv pip install --torch-backend=cu128 torch torchvision"
  uv pip install --python "$PY" --torch-backend=cu128 torch torchvision

  echo "==> 安装其余依赖（镜像：$UV_DEFAULT_INDEX）"
  uv pip install --python "$PY" -r "$ROOT/requirements.txt"

  touch "$STAMP"
fi

if [ "$INSTALL_ONLY" = "1" ]; then
  echo "==> 依赖装好了：$VENV"
  echo "    启动：SKIP_INSTALL=1 bash scripts/run_local.sh"
  exit 0
fi

[ -x "$VENV/bin/uvicorn" ] || { echo "找不到 $VENV/bin/uvicorn，先跑：bash scripts/run_local.sh --install-only" >&2; exit 1; }

echo "==> 启动服务：MODEL_PATH=$MODEL_PATH LOAD_MODE=$LOAD_MODE http://$HOST:$PORT"
echo "    （首次加载要读上百 GB 权重，日志出现 'pipeline ready' 才算加载好）"
exec "$VENV/bin/uvicorn" app.server:app --host "$HOST" --port "$PORT"