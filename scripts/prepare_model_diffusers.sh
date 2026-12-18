#!/usr/bin/env bash
# 说明：服务器上已经下载的是 SGLang/vLLM 的“原始 checkpoint”格式（FL2VA/、Ref2VA/、model_index.json）。
# diffusers 的 ModularPipeline 需要仓库根目录的 diffusers 格式组件：
#   modular_model_index.json、transformer_ref/、text_encoder/、tokenizer/、processor/、
#   vae/、audio_vae/、scheduler/、audio_scheduler/（FL2VA 还要 transformer/）
# 这个脚本只补下这些缺失的根目录组件，已经下好的 FL2VA/、Ref2VA/ 不会动。
#
# 断点续传：
#   - 默认关掉 Xet 传输（HF_HUB_DISABLE_XET=1），走经典 HTTP Range 下载，中断后重跑会接着传；
#   - 下载失败会自动重试（MAX_RETRIES，默认 30 次，每次间隔 5 秒）；
#   - SSH 容易断线的话请放在 tmux / nohup 里跑。
set -euo pipefail

MODEL_DIR="${1:-/data/MINIMAX-H3/models/MiniMax-H3}"
REPO="${HF_MODEL_REPO:-MiniMaxAI/MiniMax-H3}"
WITH_FL2VA="${WITH_FL2VA:-0}"     # 设为 1 会顺便下 FL2VA 的 diffusers 权重（transformer/）
MAX_RETRIES="${MAX_RETRIES:-30}"

# 优先用系统的 hf；没有就用 uvx 临时起一个（环境依赖用 uv 管理）
if command -v hf >/dev/null 2>&1; then
  HF_CMD=(hf)
elif command -v uvx >/dev/null 2>&1; then
  HF_CMD=(uvx --from huggingface_hub hf)
else
  echo "找不到 hf / uvx 命令：先装 uv（pip install uv），或 pip install -U huggingface_hub" >&2
  exit 1
fi

# 关掉 Xet 传输：经典 HTTP 下载器会把未完成的文件存成 .incomplete，重跑时按 Range 续传
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

INCLUDE=(
  model_index.json modular_model_index.json
  "transformer_ref/*"
  "text_encoder/*" "tokenizer/*" "processor/*"
  "vae/*" "audio_vae/*" "scheduler/*" "audio_scheduler/*"
)
if [ "$WITH_FL2VA" = "1" ]; then
  INCLUDE+=("transformer/*")
fi

# 注意：新版 hf CLI 的 --include 是“可重复选项”，每个 pattern 必须单独写一个 --include。
# 写成 --include a b c 时，后面的 b c 会被当成位置参数 filenames，导致 --include 被忽略。
INCLUDE_ARGS=()
for p in "${INCLUDE[@]}"; do
  INCLUDE_ARGS+=(--include "$p")
done

echo "==> 下载 diffusers 格式组件到 $MODEL_DIR"
echo "    仓库：$REPO（gated 仓库，若提示无权限请先 hf auth login 并在网页接受协议）"
echo "    断点续传：已下好的文件自动跳过，未完成的继续传（HF_HUB_DISABLE_XET=$HF_HUB_DISABLE_XET），失败自动重试 $MAX_RETRIES 次"

for attempt in $(seq 1 "$MAX_RETRIES"); do
  if "${HF_CMD[@]}" download "$REPO" "${INCLUDE_ARGS[@]}" --local-dir "$MODEL_DIR"; then
    break
  fi
  if [ "$attempt" -eq "$MAX_RETRIES" ]; then
    echo "!! 下载重试 $MAX_RETRIES 次仍失败，请检查网络/代理后重跑本脚本（已下部分会续传）" >&2
    exit 1
  fi
  echo "!! 第 $attempt 次下载中断，5 秒后重试（已下部分保留，断点续传）..."
  sleep 5
done

echo "==> 检查结果"
for f in modular_model_index.json transformer_ref text_encoder tokenizer processor vae audio_vae scheduler audio_scheduler; do
  if [ -e "$MODEL_DIR/$f" ]; then
    echo "  [OK] $f"
  else
    echo "  [缺失] $f" >&2
  fi
done

echo "==> 磁盘占用"
du -sh "$MODEL_DIR" 2>/dev/null || true