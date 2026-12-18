# MiniMax-H3 Ref2VA —— 纯 diffusers + FastAPI 部署（不使用 SGLang / vLLM 等加速引擎）
# 宿主机要求：NVIDIA 驱动支持 CUDA 12.8（>= r570）+ nvidia-container-toolkit
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ffmpeg：音视频兜底处理；git：用于安装 diffusers 主分支
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

# PyTorch cu128（CUDA 12.8 运行时，torch wheel 自带 CUDA / cuDNN 动态库）
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /app
COPY app /app/app

EXPOSE 8000
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]