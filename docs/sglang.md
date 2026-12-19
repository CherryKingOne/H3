# SGLang 加速部署（sglang 分支）

这个分支用 **SGLang 官方 Docker 镜像 `lmsysorg/sglang:v0.5.19-cu129`** 跑 MiniMax-H3 的 Ref2VA（参考素材生视频），替代 `main` 分支的 diffusers + FastAPI 方案。

和 `main` 的区别一眼看懂：

| | `main` 分支（diffusers） | `sglang` 分支（本分支） |
|---|---|---|
| 推理引擎 | diffusers `ModularPipeline` + PyTorch | SGLang v0.5.19（Docker） |
| 接口 | `POST /v1/ref2va`（multipart，同步返回 mp4） | SGLang 自带 `POST /v1/videos`（JSON，异步任务） |
| 默认端口 | `8000` | `30010` |
| 权重格式 | diffusers 组件（额外下了 144GB） | **原始 checkpoint 根目录**（`FL2VA/`、`Ref2VA/`），diffusers 组件用不到 |
| 低显存方案 | 手动 int8 量化 + block offload | 官方 4090 消费卡配方：`kitchen_int8` + DiT/text_encoder 逐层 offload |
| 速度 | 一条几分钟（参考实现） | 官方 4090 24GB 实测：1344×768 / 107 帧 / 20 步 T2VA 约 303s（`kitchen_int8` + FA），换近似 attention 可到 175s |

## 为什么是 v0.5.19-cu129

你的服务器条件（都改不了）：48GB 魔改 RTX 4090（Ada，CC 8.9）、94GB 内存、1TB 数据盘、驱动 `570.133.07`（**CUDA 上限 12.8**）、Python 3.12。

- 最新 SGLang 要求 CUDA 13（驱动 580+ / CUDA 13 Toolkit）；**SGLang 从 v0.5.20 起只发 cu130 镜像**，最后一个 CUDA 12 镜像是 `lmsysorg/sglang:v0.5.19-cu129`（也是最后一个 CUDA 12 lane，PyTorch 2.13）。
- v0.5.19（2026-09-05 发布）正好带了 **MiniMax-H3 的 RTX 4090 24GB 消费卡配方**：`--quantization kitchen_int8`（4090 上走 `comfy-kitchen` 的 ConvRot INT8 kernel）+ DiT / text_encoder 逐层 offload + FlashAttention，官方实测 GPU 峰值约 18GB。
- vLLM-Omni 要 CUDA 13，而且低显存配方是双卡 + 384GiB 级主机内存，不适用。

> 注意：当前官网 cookbook 里的 `--quantization convrot_int8` 是后续版本的名字；**v0.5.19 里叫 `kitchen_int8`**，本分支脚本已经按 v0.5.19 的实际参数写死。

## 你的机器对应的预置参数

| 项 | 值 |
|---|---|
| 模型根目录 | `/data/MINIMAX-H3/models/MiniMax-H3`（含 `FL2VA/`、`Ref2VA/`、`model_index.json`） |
| 参考素材目录 | `/data/MINIMAX-H3/media`（挂进容器 `/data/minimax-h3`，只读） |
| 容器内模型路径 | `/models/MiniMax-H3`（只读） |
| 启动参数 | `--model-variant ref2va --quantization kitchen_int8 --attention-backend fa --performance-mode memory --layerwise-offload-components dit,text_encoder --dit-offload-prefetch-size 1 --dit-layerwise-resident-layers 4 --enable-torch-compile false` |
| 首启建议先停掉 | `main` 分支的 diffusers 服务（常驻 host 内存约 75GB） |

显存/内存说明：

- 官方 24GB 4090 配方是 `--dit-layerwise-resident-layers 0`（DiT 全部层流式从磁盘读）。你是 48GB 显存 + 94GB 内存，默认从 **4** 起步（官方消费卡调优指南里 ~96GB 主机内存档建议值），日志里看 `Layerwise offload: host memory available ... GiB`，稳的话逐步调到 8 / 12 / 16。
- 不要把 `vae` 放进 `--layerwise-offload-components`（会把 VAE decode 每 tile 的 ~9GB 权重反复搬运），脚本和 compose 都已经只写 `dit,text_encoder`。
- 流式读盘需要 PCIe4 NVMe（约 6–7GB/s）才盖得住；SATA SSD 会成瓶颈。可以先 `lsblk -d -o NAME,ROTA,MODEL` 确认数据盘是 NVMe。
- 试通 SGLang 后，之前 `prepare_model_diffusers.sh` 下的 144GB diffusers 组件（`transformer_ref/`、`text_encoder/`、`vae/` 等）SGLang 用不到，可以删掉腾空间；但删了之后 `main` 分支的 diffusers 方案就不能直接跑了，想保留就留着。

## 0. 前置：Docker + NVIDIA Container Toolkit

服务器上还没装 Docker 的话先装（已装可跳过）：

```bash
curl -fsSL https://get.docker.com | bash -s docker --mirror Aliyun
apt-get update && apt-get install -y nvidia-container-toolkit
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

# 验证：能打印出 4090 就 OK
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## 1. 冒烟测试：确认 570 驱动能带动 cu129（最重要）

官方 CUDA 12.9 的最低驱动是 575 系列，你的驱动是 `570.133.07`（CUDA 12 小版本兼容通常能用，且镜像元数据 `NVIDIA_REQUIRE_CUDA` 已把 570 分支列入兼容范围，但必须实测）：

```bash
cd /data/docker/H3
git checkout sglang      # 第一次拉分支：git fetch origin sglang && git checkout sglang
git pull

bash scripts/run_sglang.sh smoke
```

它会拉 `lmsysorg/sglang:v0.5.19-cu129`（约 10–20GB），再在容器里用 cu129 的 PyTorch 做一次 CUDA matmul。通过时输出类似：

```
torch: 2.13.x+cu129 | torch.version.cuda: 12.9
cuda available: True
gpu: NVIDIA GeForce RTX 4090 | capability: (8, 9) | vram GiB: 48.0
matmul ok, sum = ...
sglang: 0.5.19
comfy_kitchen: 未安装（正常，start 步骤会构建衍生镜像装上）
```

- **如果报 `CUDA driver version is insufficient for CUDA runtime version`**：说明 570 驱动带不动 cu129，这条 SGLang 路线在你的机器上走不通。退回 `main` 分支的 diffusers 方案即可，别删 diffusers 组件。
- 再跑一步检查镜像里的 CLI 参数和 `comfy_kitchen`：

```bash
bash scripts/run_sglang.sh flags
```

正常会打印 `model-variant / quantization / attention-backend / ...` 全部 `[OK]`。`comfy_kitchen` 显示 `[缺]` 不用管，下一步 `start` 会构建衍生镜像自动补装（清华 PyPI 源）。

## 2. 停掉 diffusers 服务，启动 SGLang

```bash
# 1) 停掉 main 分支的 diffusers 服务，释放约 75GB 内存（如果在 tmux/nohup 里跑，用 pkill）
pkill -f "uvicorn app.server:app" || true
free -g      # 确认 available 有 80GB 以上

# 2) 构建衍生镜像（补装 comfy-kitchen）+ 后台启动
bash scripts/run_sglang.sh start

# 3) 跟踪日志：首次加载要读上百 GB 权重 + 预热，耐心等
bash scripts/run_sglang.sh logs
```

等就绪（另开一个终端）：

```bash
bash scripts/run_sglang.sh status
# 看到 GET http://127.0.0.1:30010/health -> {"status":"ok"} (HTTP 200) 才算好
# 加载/预热阶段 /health 返回 503，属于正常
```

`start` 默认参数（都可以用环境变量改，见第 5 节）：

```
--model-path /models/MiniMax-H3 --model-variant ref2va --quantization kitchen_int8 \
--attention-backend fa --performance-mode memory \
--layerwise-offload-components dit,text_encoder \
--dit-offload-prefetch-size 1 --dit-layerwise-resident-layers 4 \
--enable-torch-compile false --host 0.0.0.0 --port 30010
```

容器后台运行，名字 `h3-sglang`，宿主机端口 `30010`。也可以不用脚本，直接 `docker compose -f docker-compose.sglang.yml up -d --build`。

## 3. 生成视频（Ref2VA）

### 方式 A：用脚本（推荐，一条命令搞定）

```bash
cd /data/docker/H3
python3 scripts/sglang_ref2va.py \
  --prompt '<Picture 1> 中的人物对着镜头微笑，镜头缓慢推近，画面稳定。' \
  --image "/data/docker/H3/人物.png" \
  --seconds 5 --seed 3101 \
  -o ref2va_sglang.mp4
```

脚本会：把参考图片复制到 `/data/MINIMAX-H3/media/`（这个目录已经挂进容器 `/data/minimax-h3`）→ `POST /v1/videos` → 每 2 秒轮询 `GET /v1/videos/{id}` → 完成后下载 mp4。支持 `--image` / `--video` / `--video-audio` / `--audio` 重复传多个，按同模态顺序对应 prompt 里的 `<Picture 1>`、`<Video 1>`、`<Audio 1>`（从 1 开始）。

### 方式 B：裸 curl（想直接看请求长什么样）

```bash
# 1) 准备容器里能读到的参考文件：宿主机 /data/MINIMAX-H3/media -> 容器 /data/minimax-h3
mkdir -p /data/MINIMAX-H3/media
cp "/data/docker/H3/人物.png" /data/MINIMAX-H3/media/ref.png

# 2) 提交异步任务，拿到 video_id
VIDEO_ID=$(curl -sS -X POST http://127.0.0.1:30010/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "MiniMaxAI/MiniMax-H3",
    "prompt": "<Picture 1> 中的人物对着镜头微笑，镜头缓慢推近，画面稳定。",
    "seconds": 5,
    "task": "ref2va",
    "conditions": [
      {"type": "image", "uri": "file:///data/minimax-h3/ref.png", "role": "reference"}
    ],
    "target": {"short_edge": 768, "aspect_ratio": "auto", "duration_seconds": 5.0},
    "num_outputs_per_prompt": 1,
    "num_inference_steps": 50,
    "flow_shift": 12.0,
    "audio_flow_shift": 3.0,
    "seed": 3101
  }' | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])')
echo "$VIDEO_ID"

# 3) 轮询状态，直到 "status":"completed"（失败是 "failed"）
curl -sS "http://127.0.0.1:30010/v1/videos/${VIDEO_ID}"

# 4) 下载 mp4
curl -sS -L "http://127.0.0.1:30010/v1/videos/${VIDEO_ID}/content" -o ref2va_sglang.mp4
```

## 4. 接口速查（SGLang v0.5.19 自带）

Base URL：服务器本机 `http://127.0.0.1:30010`，外网 `http://117.50.191.82:30010`（需要安全组/防火墙放行 TCP 30010；**服务没有鉴权，不建议长期裸奔公网**，可走 `ssh -N -L 30010:127.0.0.1:30010 root@117.50.191.82`）。

| 接口 | 方法 | 用途 |
|---|---|---|
| `/health` | GET | 健康检查，预热完成后返回 `{"status":"ok"}`（200），预热中 503 |
| `/v1/videos` | POST | 提交生成任务，立即返回 `id` 和 `status: "queued"` |
| `/v1/videos/{id}` | GET | 查状态：`queued` / `in_progress` / `completed` / `failed`，还有 `progress`、`inference_time_s`、`peak_memory_mb` |
| `/v1/videos/{id}/content` | GET | 任务 `completed` 后下载 MP4（H.264 24fps + AAC 32kHz 立体声） |
| `/v1/videos` | GET | 列出任务 |

`POST /v1/videos` 常用字段（Ref2VA）：

| 字段 | 说明 |
|---|---|
| `model` | `MiniMaxAI/MiniMax-H3` |
| `prompt` | 提示词，用 `<Picture 1>` / `<Video 1>` / `<Audio 1>` 引用素材，按同模态顺序从 1 开始 |
| `task` | 固定 `ref2va` |
| `conditions` | 参考素材数组：`{"type": "image" \| "video" \| "video_audio" \| "audio", "uri": "file:///data/minimax-h3/xxx", "role": "reference"}`；视频可加 `start_time_seconds` 选片段；至少 1 个，上限 9 图 / 3 视频 / 3 音频 / 共 12 |
| `seconds` | 时长，整数 4–15（秒）；`target.duration_seconds` 也要填一致 |
| `target` | `{"short_edge": 768, "aspect_ratio": "auto" 或 "16:9" 等, "duration_seconds": 5.0}`；ref2va 下 `auto` 走 16:9 兜底 |
| `num_inference_steps` | 去噪步数，官方示例 50（越少越快，但会偏离官方质量档） |
| `flow_shift` / `audio_flow_shift` | 视频 / 音频 flow shift，官方示例 12.0 / 3.0 |
| `seed` | 随机种子 |
| `num_outputs_per_prompt` | 每次输出个数，官方示例 1 |

几个坑：

- `conditions[].uri` 里的 `file://` 路径是 **容器里** 看到的路径，必须放 `/data/minimax-h3/` 下（= 宿主机 `/data/MINIMAX-H3/media/`）；`scripts/sglang_ref2va.py` 会自动帮你复制过去。用 compose 或 `run_sglang.sh` 启动才有这个挂载。
- `quality`：v0.5.19 的 `quality: "high"`（Cache-DiT）**只接受 4×H200 特定负载**，4090 上不要传，省略即默认 `lossless`。
- 音频不能单独当参考，必须同时给图片或视频。
- 输出固定 24fps，时长由 `target.duration_seconds`（4–15 秒）控制。

## 5. 调优（48GB 显存 + 94GB 内存）

`scripts/run_sglang.sh start` 认这些环境变量（`docker-compose.sglang.yml` 也认同一套）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `MODEL_DIR` | `/data/MINIMAX-H3/models/MiniMax-H3` | 模型根目录（挂到容器 `/models/MiniMax-H3` 只读） |
| `MEDIA_DIR` | `/data/MINIMAX-H3/media` | 参考素材目录（挂到容器 `/data/minimax-h3` 只读） |
| `OUTPUT_DIR` | `./sglang_outputs` | 输出目录（挂到容器 `/outputs`） |
| `PORT` | `30010` | 宿主机端口（容器内固定 30010） |
| `MODEL_VARIANT` | `ref2va` | 只服务 Ref2VA；要 t2va/fl2va 需要 `FL2VA/` 另起一个实例（换端口） |
| `QUANTIZATION` | `kitchen_int8` | v0.5.19 的 INT8 ConvRot 量化；设为空字符串（`QUANTIZATION= bash scripts/run_sglang.sh start`）则不传，走 BF16 基线（更慢） |
| `ATTN_BACKEND` | `fa` | `fa` 精确/保真；`sage_attn`、`sol_attn` 是近似注意力，更快但画质略降（见下） |
| `DIT_RESIDENT_LAYERS` | `4` | DiT 常驻显存的层数。**最值得调的就是它**：0 是官方 24GB 卡值，你 48GB 卡从 4 试到 8 / 12 / 16，看是否 CUDA OOM、以及日志里的 host memory 提示 |
| `DIT_PREFETCH` | `1` | DiT 层预取数量（先用 1） |
| `HF_HUB_OFFLINE` | `1` | 不联网；若报缺 hub 文件，用 `HF_HUB_OFFLINE=0` 重试 |
| `SKIP_BUILD` | `0` | 设 1 直接用官方镜像启动（没装 comfy-kitchen，`kitchen_int8` 会报错，不建议） |

速度参考（SGLang v0.5.19 官方文档里 RTX 4090 24GB 实测：1344×768、107 帧、20-NFE T2VA，GPU 峰值约 18GB）：

| 配置 | 端到端耗时 | 相对 BF16 | PSNR vs BF16 |
|---|---:|---:|---:|
| BF16 + FlashAttention | 405.6 s | 1.00× | — |
| `kitchen_int8` + `fa` | 303.3 s | 1.34× | 24.81 dB |
| `kitchen_int8` + `sol_attn` | 223.9 s | 1.81× | 24.44 dB |
| `kitchen_int8` + `sage_attn` | 174.9 s | 2.32× | 23.51 dB |

- 想试 `sage_attn`：衍生镜像里默认没装 SageAttention，需要自己 `pip install sageattention`；先跑通默认的 `fa`，有需要再折腾。
- `--enable-torch-compile true` 在 H3 上会改变数值输出，官方推荐保持 `false`（脚本已写死）。
- 数据盘是 NVMe 才吃得消层流式读取；`lsblk -d -o NAME,ROTA,MODEL` 看一眼。

## 6. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `CUDA driver version is insufficient for CUDA runtime version` | 570 驱动带不动 cu129 → 此路不通，回 `main` 分支 diffusers 方案 |
| `kitchen_int8 quantization requires the comfy-kitchen package` | 用了 `SKIP_BUILD=1` 或直接跑官方镜像。去掉 `SKIP_BUILD` 让 `start` 构建衍生镜像（Dockerfile.sglang 里装了 `comfy-kitchen`） |
| `unknown runtime nvidia` / 容器里看不到 GPU | NVIDIA Container Toolkit 没配好：`nvidia-ctk runtime configure --runtime=docker && systemctl restart docker`，再 `docker run --rm --gpus all ... nvidia-smi` 验证 |
| 宿主机 `OOM kill` / 进程被杀 | 先确认 diffusers 服务已停、`free -g` 看 available；同时别把 `DIT_RESIDENT_LAYERS` 调太离谱（它吃的是 GPU 显存，但加载时 host 内存也吃紧） |
| 请求报 `file:///data/minimax-h3/...` 找不到文件 | 素材要放到宿主机 `MEDIA_DIR`（默认 `/data/MINIMAX-H3/media`）；容器只认 `/data/minimax-h3/` 这个挂载点 |
| `/health` 一直 503 | 还没加载/预热完，看 `bash scripts/run_sglang.sh logs`；首次要读上百 GB 权重 |
| 想切回 diffusers 方案 | `bash scripts/run_sglang.sh stop` → `git checkout main` → `SKIP_INSTALL=1 bash scripts/run_local.sh` |

## 7. 文件清单（本分支新增）

| 文件 | 作用 |
|---|---|
| `Dockerfile.sglang` | 基于 `lmsysorg/sglang:v0.5.19-cu129`，补装 `comfy-kitchen==0.2.32`（清华 PyPI 源，版本可用 `COMFY_KITCHEN_VERSION` 覆盖） |
| `docker-compose.sglang.yml` | 等价的 compose 启动方式（适合习惯 compose 的场景） |
| `scripts/run_sglang.sh` | `smoke` / `flags` / `start` / `logs` / `status` / `stop` / `pull` 一键脚本 |
| `scripts/sglang_ref2va.py` | 调用 `/v1/videos` 的 Ref2VA 客户端（复制素材、提交、轮询、下载 mp4，只用标准库） |

参考来源：SGLang 官方 cookbook《MiniMax-H3》（对应 v0.5.19 标签的 `docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx`）、SGLang v0.5.19 release notes、Docker Hub `lmsysorg/sglang` 标签列表。