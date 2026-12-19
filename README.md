# MiniMax-H3 Ref2VA 本地部署（diffusers + FastAPI，不用 SGLang / vLLM）

> **分支说明**
> - `main`：diffusers + FastAPI 方案（`/v1/ref2va`，端口 8000），本文档描述的就是它。
> - `sglang`：SGLang 加速方案——`lmsysorg/sglang:v0.5.19-cu129` Docker 镜像 + 4090 消费卡配方（`kitchen_int8` + 逐层 offload），SGLang 自带 `/v1/videos` 异步接口，端口 30010。面向 48GB 4090 / 驱动 570（CUDA 12.8 封顶）/ 94GB 内存。完整说明见 **[docs/sglang.md](docs/sglang.md)**。

这套文件用 **diffusers 官方 `ModularPipeline`（workflow="ref2va"）+ FastAPI** 把 MiniMax-H3 的 Ref2VA 参考生视频模型包成 HTTP 服务，全程不依赖 SGLang、vLLM、ComfyUI 这类推理/加速框架，只用 PyTorch（CUDA 12.8）、diffusers、transformers。

| 文件 | 作用 |
|---|---|
| `Dockerfile` | CUDA 12.8 环境的 Python 3.12 镜像：uv 管理依赖（清华 PyPI 镜像）+ torch cu128 + diffusers>=0.43 + FastAPI 等 |
| `requirements.txt` | Python 依赖（torch 在 Dockerfile 里单独用 cu128 源安装） |
| `docker-compose.yml` | 推荐启动方式：挂载模型目录、开 GPU、环境变量 |
| `scripts/prepare_model_diffusers.sh` | 补下 diffusers 需要的仓库根目录组件 |
| `scripts/run_local.sh` | **源码方式**：不用 Docker，宿主机上用 uv 虚拟环境（`.venv/`）直接启动服务 |
| `scripts/run_docker.sh` | 不想用 compose 时的一键 build + run 脚本 |
| `app/server.py` | FastAPI 服务：加载模型，暴露 `/v1/ref2va`、`/healthz` |
| `docs/` | **接口文档**，一个接口一个文件：[docs/README.md](docs/README.md)（索引）｜[docs/ref2va.md](docs/ref2va.md)（生成视频）｜[docs/healthz.md](docs/healthz.md)（健康检查） |
| `Dockerfile.sglang` | （**sglang 分支**）基于 `lmsysorg/sglang:v0.5.19-cu129` 的镜像，补装 `comfy-kitchen` |
| `docker-compose.sglang.yml` | （**sglang 分支**）SGLang 服务 compose（端口 30010，接口 `/v1/videos`） |
| `scripts/run_sglang.sh` | （**sglang 分支**）冒烟测试 / 参数自检 / 启动 / 日志 / 状态 / 停止 |
| `scripts/sglang_ref2va.py` | （**sglang 分支**）向 SGLang `/v1/videos` 提交 Ref2VA 并下载 mp4 的小客户端 |
| `docs/sglang.md` | （**sglang 分支**）SGLang 加速部署完整步骤、接口字段与调优 |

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

> 如果卡在 `uv python install`（要连 GitHub 下 Python 3.12），给这一步临时挂个代理，或者自己装好 Python 3.11+ 后指定 `PYTHON_BIN=/path/to/python3.12 bash scripts/run_local.sh`。
> int8 模式权重常驻 host 内存约 75GB，建议内存 >= 96GB（脚本会自检并提示）。

### 方式 B：Docker（compose 或脚本）

```bash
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

首次启动要加载上百 GB 权重：Docker 方式看 `docker logs -f h3-ref2va`，源码方式看 `tail -f run_local.log`，出现 `pipeline ready` 才算好。

依赖安装说明（Docker 和源码方式同一套）：统一用 **uv** 装包——uv 本体和普通包走清华 PyPI 镜像（`UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple`），torch 用 `uv pip install --torch-backend=cu128` 走 PyTorch 官方 cu128 源；diffusers 用 0.43+ 稳定版（已自带 MiniMax-H3 的 ModularPipeline），不需要再从 GitHub 装。

## 2. 验证和调用

> 每个接口的完整说明（全部字段、响应、错误码、多参考示例、Python 示例）见 `docs/`：[docs/README.md](docs/README.md) ｜ [docs/ref2va.md](docs/ref2va.md) ｜ [docs/healthz.md](docs/healthz.md)。下面只是最简示例。

```bash
curl http://127.0.0.1:8000/healthz
```

生成参考视频（multipart 表单，返回 mp4）：

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/ref2va \
  --form-string 'prompt=<Picture 1> 中的人物对着镜头微笑，镜头缓慢推近，画面稳定。' \
  -F 'num_frames=124' \
  -F 'seed=3101' \
  -F 'height=544' \
  -F 'width=960' \
  -F 'images=@/path/to/reference.png' \
  -o ref2va.mp4 -w 'HTTP %{http_code}，耗时 %{time_total}s\n'
```

> `prompt` 用 `--form-string` 而不是 `-F`：prompt 以 `<Picture 1>` 开头，curl 的 `-F` 遇到 `<` 开头的值会当成“从本地文件读内容”，报 `curl: (26) ...`，请求发不出去。其它字段照常用 `-F`。

字段速览：

- `prompt`（必填）：用 `<Picture 1>`、`<Video 1>`、`<Audio 1>` 引用上传的参考素材，按同模态上传顺序从 1 开始编号
- `images` / `videos` / `audios`：可各传多个（同名字段多次 `-F`）；官方上限 9 图 / 3 视频 / 3 音频 / 共 12 个；视频、音频每段建议 2–15 秒
- `num_frames`：默认 `124` ≈ 5 秒@24fps，整体时长要落在 5–15 秒
- `seed`，可选 `height` / `width`（32 的倍数，要么都传要么都不传；不传用默认 768 短边画布）

服务启动后也可以直接打开 `http://127.0.0.1:8000/docs` 用 Swagger UI 试接口。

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

> **SGLang 加速分支（`sglang`）怎么用**：切到 `sglang` 分支后走 SGLang Docker，不用本文件的 `run_local.sh` / `run_docker.sh`。
>
> ```bash
> bash scripts/run_sglang.sh smoke   # 先验证 570 驱动能带动 cu129
> bash scripts/run_sglang.sh flags
> bash scripts/run_sglang.sh start   # 启动前先停掉 main 的 diffusers 服务，释放约 75GB 内存
> bash scripts/run_sglang.sh logs    # 等 /health 返回 200（{"status":"ok"}）
> python3 scripts/sglang_ref2va.py --prompt '<Picture 1> 中的人物对着镜头微笑' --image 人物.png -o out.mp4
> ```
>
> 完整步骤、接口字段、调优参数（`DIT_RESIDENT_LAYERS`、`ATTN_BACKEND` 等）见 [docs/sglang.md](docs/sglang.md)。

- 常见报错：`ValueError: low_cpu_mem_usage cannot be False or None when using quantization.` — diffusers 0.43 的 MiniMax-H3 文档示例里写了 `low_cpu_mem_usage=False`，但 0.43 代码在量化加载时强制要求 `low_cpu_mem_usage=True`（默认值），传 False 会直接报错。本仓库 `app/server.py` 已去掉该参数，`git pull` 后重跑即可。
- 启动日志里 torchao 的 `Failed to load ... _C_mxfp8 / _C_cutlass_90a` 警告只是 torchao 的可选 GPU kernel（Blackwell mxfp8、SM90 CUTLASS）没加载，int8 weight-only 用不到，可以忽略。

- 这是 diffusers 的参考实现，没有 SGLang 的 Ulysses 多卡并行、在线 FP8、稀疏注意力、Cache-DiT 等优化，一条几分钟属于正常。
- 服务里用一把锁把生成串行化（单卡同时只跑一个请求）；要并发就起多个实例。
- 如果 `from diffusers import ModularPipeline` 报错，说明环境里的 diffusers 太旧——Dockerfile / run_local.sh 装的都是 diffusers>=0.43；Docker 方式重新 build，源码方式 `rm -rf .venv` 后重跑即可。
- 参考来源：Hugging Face 模型卡 `MiniMaxAI/MiniMax-H3`、diffusers 的 MiniMax-H3 文档（`ModularPipeline` / Ref2VA 示例 / 显存配方）。