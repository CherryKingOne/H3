# MiniMax-H3 Ref2VA —— 纯 diffusers + FastAPI 部署（不使用 SGLang / vLLM 等加速引擎）
# 宿主机要求：NVIDIA 驱动支持 CUDA 12.8（>= r570）+ nvidia-container-toolkit
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple

# ffmpeg：音视频兜底处理
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# 用 uv 管理依赖；uv 本体也从清华 PyPI 镜像装
RUN pip install --no-cache-dir uv -i https://pypi.tuna.tsinghua.edu.cn/simple

# PyTorch cu128：uv 的 --torch-backend 会自动走 PyTorch cu128 源，其余依赖走清华镜像
RUN uv pip install --system --no-cache --torch-backend=cu128 torch torchvision

# 其余依赖（diffusers>=0.43 已自带 MiniMax-H3 的 ModularPipeline）走清华镜像
COPY requirements.txt /tmp/requirements.txt
RUN uv pip install --system --no-cache -r /tmp/requirements.txt

WORKDIR /app
COPY app /app/app

EXPOSE 8000
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]