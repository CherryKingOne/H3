# MiniMax-H3 Ref2VA 本地部署（diffusers + FastAPI，不用 SGLang / vLLM）

这套文件用 **diffusers 官方 `ModularPipeline`（workflow="ref2va"）+ FastAPI** 把 MiniMax-H3 的 Ref2VA 参考生视频模型包成 HTTP 服务，全程不依赖 SGLang、vLLM、ComfyUI 这类推理/加速框架，只用 PyTorch（CUDA 12.8）、diffusers、transformers。

| 文件 | 作用 |
|---|---|
| `Dockerfile` | CUDA 12.8 环境的 Python 3.12 镜像：uv 管理依赖（清华 PyPI 镜像）+ torch cu128 + diffusers>=0.43 + FastAPI 等 |
| `requirements.txt` | Python 依赖（torch 在 Dockerfile 里单独用 cu128 源安装） |
| `docker-compose.yml` | 推荐启动方式：挂载模型目录、开 GPU、环境变量 |
| `scripts/prepare_model_diffusers.sh` | 补下 diffusers 需要的仓库根目录组件 |
| `scripts/run_docker.sh` | 不想用 compose 时的一键 build + run 脚本 |
| `app/server.py` | FastAPI 服务：加载模型，暴露 `/v1/ref2va`、`/healthz` |

## 0. 先补下 diffusers 格式的权重（重要）

你服务器上现在 `/data/MINIMAX-H3/models/MiniMax-H3/` 里是 SGLang/vLLM 的**原始 checkpoint 格式**：

```
FL2VA/  Ref2VA/  model_index.json
```

diffusers 的 `ModularPipeline` 不读 `Ref2VA/` 那套，它要的是同一个仓库根目录下的 diffusers 格式：
`modular_model_index.json`、`transformer_ref/`、`text_encoder/`、`tokenizer/`、`processor/`、`vae/`、`audio_vae/`、`scheduler/`、`audio_scheduler/`。

在服务器上执行（只需一次，已下好的 `FL2VA/`、`Ref2VA/` 不会重下）：

```bash
# 大文件下载怕 SSH 断线，建议放 tmux 里跑（tmux new -s h3，Ctrl+B 再按 D 退出）
bash scripts/prepare_model_diffusers.sh /data/MINIMAX-H3/models/MiniMax-H3
```

- 中断了直接重跑同一条命令即可：脚本默认关掉 Xet（`HF_HUB_DISABLE_XET=1`），走 HTTP Range 断点续传，失败还会自动重试 30 次。
- 每个 `--include` 只跟一个 pattern（新版 `hf` CLI 的 `--include` 是可重复选项；写成 `--include a b c` 会把 `b c` 当成文件名，导致 `--include` 被忽略）。

等价的手动命令：

```bash
pip install -U huggingface_hub
hf auth login   # 仓库是 gated，需要先在模型页接受协议
hf download MiniMaxAI/MiniMax-H3 \
  --include model_index.json --include modular_model_index.json \
  --include "transformer_ref/*" --include "text_encoder/*" --include "tokenizer/*" \
  --include "processor/*" --include "vae/*" --include "audio_vae/*" \
  --include "scheduler/*" --include "audio_scheduler/*" \
  --local-dir /data/MINIMAX-H3/models/MiniMax-H3
```

- 国内网络可以先 `export HF_ENDPOINT=https://hf-mirror.com`。
- 没装 `hf` 也没关系：脚本会自动回退到 `uvx --from huggingface_hub hf`（有 uv 即可）。
- BF16 下 `transformer_ref` 约 61.7GB、`text_encoder`（Qwen3-VL）约 62.1GB，加上 VAE 等，额外要预留约 130GB 磁盘。

## 1. 启动（在 H3 目录下）

```bash
cd H3
docker compose up -d --build
# 或者
bash scripts/run_docker.sh
```

常用环境变量（compose 或 `run_docker.sh` 都认）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `HOST_MODEL_DIR` | `/data/MINIMAX-H3/models/MiniMax-H3` | 宿主机模型目录，挂到容器 `/models/MiniMax-H3`（只读） |
| `PORT` | `8000` | 对外端口 |
| `LOAD_MODE` | `int8` | `int8`（默认，48GB 卡）或 `bf16`（80GB 卡），见下面显存表 |
| `MEMORY_RESERVE_MARGIN` | 空 | 传给 `enable_auto_cpu_offload`，比如 `12GB` |
| `ATTN_BACKEND` | 空 | Hopper 卡可设 `_flash_3_hub`（官方说约快 3 倍） |

首次启动要加载上百 GB 权重，`docker logs -f h3-ref2va` 看到 `pipeline ready` 才算好。

依赖安装说明：镜像里统一用 **uv** 装包——uv 本体和普通包走清华 PyPI 镜像（`UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple`），torch 用 `uv pip install --torch-backend=cu128` 走 PyTorch 官方 cu128 源；diffusers 用 0.43+ 稳定版（已自带 MiniMax-H3 的 ModularPipeline），不需要再从 GitHub 装。

## 2. 验证和调用

```bash
curl http://127.0.0.1:8000/healthz
```

生成参考视频（multipart 表单，返回 mp4）：

```bash
curl -X POST http://127.0.0.1:8000/v1/ref2va \
  -F 'prompt=Use <Picture 1> as the visual subject and <Audio 1> as the sound reference, with coherent natural motion.' \
  -F 'num_frames=124' \
  -F 'seed=3101' \
  -F 'images=@/path/to/reference.png' \
  -F 'audios=@/path/to/reference.mp3' \
  -o ref2va.mp4
```

字段说明：

- `prompt`（必填）：用 `<Picture 1>`、`<Video 1>`、`<Audio 1>` 引用上传的参考素材，按同模态从 1 开始编号
- `images` / `videos` / `audios`：可各传多个（同名字段多次 `-F`）；上限 9 图 / 3 视频 / 3 音频 / 共 12 个；视频、音频每段 2–15 秒
- `num_frames`：必填，`124` ≈ 5 秒@24fps，整体时长要落在 5–15 秒
- `seed`，可选 `height` / `width`（32 的倍数；不传用默认 768 短边）

## 3. 显存怎么选 LOAD_MODE

| 卡 | LOAD_MODE | 说明 |
|---|---|---|
| 单卡 48GB（RTX 6000 Ada / L40S / A6000） | `int8`（默认） | 沿用 diffusers 文档的 int8 + block 级 offload 配方，48GB 余量更大（实测 block offload 峰值约 21GB） |
| 24–32GB（4090/5090） | `int8` | diffusers 文档的低显存配方：两个大组件 int8 量化 + transformer block 级 offload；host 内存约 75GB+ |
| 单卡 80GB（A100/H100） | `bf16` | 官方 `ComponentsManager` 自动 CPU offload：权重放 host 内存，按需搬上 GPU |
| 12–16GB | — | 文档还要求再给视频 VAE 做 leaf 级 offload + 960×544 小画布，本脚本没带 |

默认就是 `int8`（48GB 卡），直接启动即可：

```bash
docker compose up -d --build
# 或
bash scripts/run_docker.sh
```

`bf16` 模式下权重全在 host 内存里，建议内存 ≥ 128GB（61.7GB transformer + 62.1GB text encoder）。

## 4. 说明和限制

- 这是 diffusers 的参考实现，没有 SGLang 的 Ulysses 多卡并行、在线 FP8、稀疏注意力、Cache-DiT 等优化，一条几分钟属于正常。
- 服务里用一把锁把生成串行化（单卡同时只跑一个请求）；要并发就起多个实例。
- 如果 `from diffusers import ModularPipeline` 报错，说明环境里的 diffusers 太旧——Dockerfile 装的是 diffusers>=0.43，重新 build 即可。
- 参考来源：Hugging Face 模型卡 `MiniMaxAI/MiniMax-H3`、diffusers 的 MiniMax-H3 文档（`ModularPipeline` / Ref2VA 示例 / 显存配方）。