#!/usr/bin/env bash
# 说明：服务器上已经下载的是 SGLang/vLLM 的“原始 checkpoint”格式（FL2VA/、Ref2VA/、model_index.json）。
# diffusers 的 ModularPipeline 需要仓库根目录的 diffusers 格式组件：
#   modular_model_index.json、transformer_ref/、text_encoder/、tokenizer/、processor/、
#   vae/、audio_vae/、scheduler/、audio_scheduler/（FL2VA 还要 transformer/）
# 这个脚本只补下这些缺失的根目录组件，已经下好的 FL2VA/、Ref2VA/ 不会动。
set -euo pipefail

MODEL_DIR="${1:-/data/MINIMAX-H3/models/MiniMax-H3}"
REPO="${HF_MODEL_REPO:-MiniMaxAI/MiniMax-H3}"
WITH_FL2VA="${WITH_FL2VA:-0}"     # 设为 1 会顺便下 FL2VA 的 diffusers 权重（transformer/）

# 优先用系统的 hf；没有就用 uvx 临时起一个（环境依赖用 uv 管理）
if command -v hf >/dev/null 2>&1; then
  HF_CMD=(hf)
elif command -v uvx >/dev/null 2>&1; then
  HF_CMD=(uvx --from huggingface_hub hf)
else
  echo "找不到 hf / uvx 命令：先装 uv（pip install uv），或 pip install -U huggingface_hub" >&2
  exit 1
fi

INCLUDE=(
  model_index.json modular_model_index.json
  "transformer_ref/*"
  "text_encoder/*" "tokenizer/*" "processor/*"
  "vae/*" "audio_vae/*" "scheduler/*" "audio_scheduler/*"
)
if [ "$WITH_FL2VA" = "1" ]; then
  INCLUDE+=("transformer/*")
fi

echo "==> 下载 diffusers 格式组件到 $MODEL_DIR"
echo "    仓库：$REPO（gated 仓库，若提示无权限请先 hf auth login 并在网页接受协议）"
"${HF_CMD[@]}" download "$REPO" --include "${INCLUDE[@]}" --local-dir "$MODEL_DIR"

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