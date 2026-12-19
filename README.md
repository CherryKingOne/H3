# MiniMax-H3 Ref2VA 本地部署（diffusers + FastAPI，不用 SGLang / vLLM）

这套文件用 **diffusers 官方 `ModularPipeline`（workflow="ref2va"）+ FastAPI** 把 MiniMax-H3 的 Ref2VA 参考生视频模型包成 HTTP 服务，全程不依赖 SGLang、vLLM、ComfyUI 这类推理/加速框架，只用 PyTorch（CUDA 12.8）、diffusers、transformers。

| 文件 | 作用 |
|---|---|
| `Dockerfile` | CUDA 12.8 环境的 Python 3.12 镜像：uv 管理依赖（清华 PyPI 镜像）+ torch cu128 + diffusers>=0.43 + FastAPI 等 |
| `requirements.txt` | Python 依赖（torch 在 Dockerfile 里单独用 cu128 源安装） |
| `docker-compose.yml` | 推荐启动方式：挂载模型目录、开 GPU、环境变量 |
| `scripts/prepare_model_diffusers.sh` | 补下 diffusers 需要的仓库根目录组件 |
| `scripts/run_local.sh` | **源码方式**：不用 Docker，宿主机上用 uv 虚拟环境（`.venv/`）直接启动服务 |
| `scripts/run_docker.sh` | 不想用 compose 时的一键 build + run 脚本 |
| `app/server.py` | FastAPI 服务，负责提交任务、查询状态、下载视频和健康检查 |
| `app/jobs.py` | 单卡任务队列，负责保存任务结果和清理过期文件 |
| `docs/` | [接口索引](docs/README.md) ｜ [异步任务](docs/jobs.md) ｜ [同步生成](docs/ref2va.md) ｜ [下载结果](docs/files.md) ｜ [健康检查](docs/healthz.md) |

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
- 这套组件实际是 61 个文件、约 144 GB（`transformer_ref` 66.3GB + `text_encoder` 66.7GB + `vae` 10.4GB + `audio_vae` 0.6GB + 其他小文件），磁盘额外预留 150GB 左右。
- 下载进度条里的 `Reconstructing (incomplete total...)` 是“写盘字节”进度，`incomplete total` 表示总数还会随文件开下继续变大，最终以 144GB 为准，不是还在走 Xet。

## 1. 启动（在 H3 目录下）

两种方式二选一。**建议先用源码方式把模型跑通**（排查依赖/显存/加载问题更直接），没问题再上 Docker。

### 方式 A：源码直接跑（不用 Docker，推荐先试）

宿主机需要有 NVIDIA 驱动（支持 CUDA 12.8，驱动 >= 570）。Python 依赖用 uv 装在仓库目录下的 `.venv/` 里，不动系统 Python：

```bash
cd /data/docker/H3
git pull
bash scripts/run_local.sh
```

首次运行会自动：没 uv 就用清华镜像 `pip install uv` → 用 Python 3.12 建 `.venv`（系统只有 3.10 时由 uv 自动下载 Python 3.12；diffusers>=0.43 要求 Python >= 3.11）→ `uv pip install --torch-backend=cu128 torch torchvision` → 装 `requirements.txt` → 启动 uvicorn。

- 只装环境不启动：`bash scripts/run_local.sh --install-only`
- 依赖已经装好、直接启动：`SKIP_INSTALL=1 bash scripts/run_local.sh`
- 依赖要重装（比如改了 requirements.txt）：`rm -rf .venv` 再跑
- 后台跑：`nohup bash scripts/run_local.sh > run_local.log 2>&1 &`，看日志 `tail -f run_local.log`
- 日志出现 `pipeline ready` 才算加载好；`curl http://127.0.0.1:8000/healthz` 返回 `"status":"ok"` 即可调用（接口用法和 Docker 方式完全一样，见第 2 节）。

源码方式认这些环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `MODEL_PATH` | `/data/MINIMAX-H3/models/MiniMax-H3` | 宿主机模型目录（直接读，不挂载） |
| `LOAD_MODE` | `int8` | `int8`（默认，48GB 卡）或 `bf16`（80GB 卡） |
| `PORT` / `HOST` | `8000` / `0.0.0.0` | 监听地址 |
| `ATTN_BACKEND` | 空 | Hopper 卡可设 `_flash_3_hub` |
| `PYTHON_BIN` | 自动找 3.13/3.12/3.11 | 指定用哪个 Python 建 venv |
| `SKIP_INSTALL` | `0` | 设 `1` 跳过依赖安装直接启动 |
| `OUTPUT_DIR` | `<项目根目录>/outputs` | 生成结果保存目录（`<job_id>.mp4`） |
| `MAX_JOBS` | `8` | 提交中、排队中和执行中的任务总数上限，达到上限后返回 HTTP 429 |
| `OUTPUT_TTL_HOURS` | `168` | 视频及成功、失败记录的保留小时数，`<=0` 不清理 |
| `PUBLIC_BASE_URL` | 空 | 查询链接和下载链接的前缀，默认按请求的 `Host` 生成 |

> 如果卡在 `uv python install`（要连 GitHub 下 Python 3.12），给这一步临时挂个代理，或者自己装好 Python 3.11+ 后指定 `PYTHON_BIN=/path/to/python3.12 bash scripts/run_local.sh`。
> int8 模式权重常驻 host 内存约 75GB，建议内存 >= 96GB（脚本会自检并提示）。

### 方式 B：Docker（compose 或脚本）

```bash
docker compose up -d --build
# 或者
bash scripts/run_docker.sh
```

Docker Compose 常用环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `HOST_MODEL_DIR` | `/data/MINIMAX-H3/models/MiniMax-H3` | 宿主机模型目录，挂到容器 `/models/MiniMax-H3`（只读） |
| `PORT` | `8000` | 对外端口 |
| `LOAD_MODE` | `int8` | `int8`（默认，48GB 卡）或 `bf16`（80GB 卡），见下面显存表 |
| `MEMORY_RESERVE_MARGIN` | 空 | 传给 `enable_auto_cpu_offload`，比如 `12GB` |
| `ATTN_BACKEND` | 空 | Hopper 卡可设 `_flash_3_hub`（官方说约快 3 倍） |
| `HOST_OUTPUT_DIR` | `./outputs` | 宿主机结果目录，挂到容器 `/app/outputs` |
| `MAX_JOBS` | `8` | 提交中、排队中和执行中的任务总数上限，达到上限后返回 HTTP 429 |
| `OUTPUT_TTL_HOURS` | `168` | 视频及成功、失败记录的保留小时数，`<=0` 不清理 |
| `PUBLIC_BASE_URL` | 空 | 查询链接和下载链接的前缀，默认按请求的 `Host` 生成 |

首次启动要加载上百 GB 权重：Docker 方式看 `docker logs -f h3-ref2va`，源码方式看 `tail -f run_local.log`，出现 `pipeline ready` 才算好。

依赖安装说明（Docker 和源码方式同一套）：统一用 **uv** 装包——uv 本体和普通包走清华 PyPI 镜像（`UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple`），torch 用 `uv pip install --torch-backend=cu128` 走 PyTorch 官方 cu128 源；diffusers 用 0.43+ 稳定版（已自带 MiniMax-H3 的 ModularPipeline），不需要再从 GitHub 装。

## 2. 验证和调用

推荐使用[异步任务](docs/jobs.md)。原有命令只需把提交地址从 `/v1/ref2va` 改成 `/v1/jobs`，表单字段保持原样。[同步接口](docs/ref2va.md)仍然可用，会等到生成结束才返回。

升级已有部署时，请同时更新 `app/server.py` 和 `app/jobs.py`，待当前任务完成后重启服务。保持原来的 `OUTPUT_DIR` 即可用旧视频的 ID 测试查询，无需重新生成。

**1. 提交一次并保存任务 ID**

在放有 `人物.png` 的目录执行。按实际部署修改 `base`。

```bash
base=http://127.0.0.1:8000
curl -sS "$base/healthz" -w '\n'
curl -sS "$base/v1/jobs" \
  --form-string 'prompt=<Picture 1> 中的人物对着镜头微笑，自然眨眼，镜头缓慢推近。' \
  -F 'images=@人物.png' -F 'height=1280' -F 'width=736' \
  -o job.json -w 'HTTP %{http_code}\n' && cat job.json
```

收到 HTTP 202 后，`job.json` 中有 `job_id` 和查询链接 `status_url`。此时可以关掉终端。每次提交都会创建新任务，提交下一条前请保留上一条的 ID。

**2. 随时查询和下载**

在同一目录运行下列命令，或直接在浏览器打开 `status_url` 并刷新。

```bash
status_url=$(python3 -c 'import json; print(json.load(open("job.json"))["status_url"])')
curl -sS "$status_url" | python3 -m json.tool
```

`queued` 显示排队位置，`running` 显示当前阶段和耗时，`failed` 时查看 `error`。看到 `succeeded` 时，打开返回的 `url` 即可播放，或按[下载示例](docs/jobs.md#3-下载视频)保存 MP4。

> `prompt` 以 `<Picture 1>` 开头时，请用 `--form-string` 发送原文。`curl -F` 会把开头的 `<` 当成读取文件的标志。

字段速览：

- `prompt`（必填）：用 `<Picture 1>`、`<Video 1>`、`<Audio 1>` 引用上传的参考素材，按同模态上传顺序从 1 开始编号
- `images` / `videos` / `audios`：可各传多个（同名字段多次 `-F`）；官方上限 9 图 / 3 视频 / 3 音频 / 共 12 个；视频、音频每段建议 2–15 秒
- `num_frames`：默认 `124` ≈ 5 秒@24fps，整体时长要落在 5–15 秒
- `seed`，可选 `height` / `width`（32 的倍数，要么都传要么都不传；不传用默认 768 短边画布）
- 结果文件保存在 `OUTPUT_DIR`（默认 `./outputs/<job_id>.mp4`），默认保留 168 小时，通过 `GET /v1/files/{filename}` 下载

服务启动后也可以直接打开 `http://127.0.0.1:8000/docs` 用 Swagger UI 试接口。

在项目根目录运行以下测试可验证提交、排队、重启恢复和下载。测试使用模拟生成器，无需 GPU 或模型权重。

```bash
uv run --python 3.12 --with fastapi --with python-multipart --with httpx2 python -m unittest discover -s tests -v
```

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

- 常见报错：`ValueError: low_cpu_mem_usage cannot be False or None when using quantization.` — diffusers 0.43 的 MiniMax-H3 文档示例里写了 `low_cpu_mem_usage=False`，但 0.43 代码在量化加载时强制要求 `low_cpu_mem_usage=True`（默认值），传 False 会直接报错。本仓库 `app/server.py` 已去掉该参数，`git pull` 后重跑即可。
- 启动日志里 torchao 的 `Failed to load ... _C_mxfp8 / _C_cutlass_90a` 警告只是 torchao 的可选 GPU kernel（Blackwell mxfp8、SM90 CUTLASS）没加载，int8 weight-only 用不到，可以忽略。

- 这是 diffusers 的参考实现，没有 SGLang 的 Ulysses 多卡并行、在线 FP8、稀疏注意力、Cache-DiT 等优化，一条几分钟属于正常。
- 异步与同步任务共用一个队列，按入队顺序逐个执行。每个 `OUTPUT_DIR` 只运行一个服务进程。重启后保留已完成的任务记录，中断的任务会标记为失败，需重新提交。
- 如果 `from diffusers import ModularPipeline` 报错，说明环境里的 diffusers 太旧——Dockerfile / run_local.sh 装的都是 diffusers>=0.43；Docker 方式重新 build，源码方式 `rm -rf .venv` 后重跑即可。
- 参考来源：Hugging Face 模型卡 `MiniMaxAI/MiniMax-H3`、diffusers 的 MiniMax-H3 文档（`ModularPipeline` / Ref2VA 示例 / 显存配方）。
