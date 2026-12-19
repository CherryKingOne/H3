"""MiniMax-H3 Ref2VA 本地部署服务（纯 diffusers，不使用 SGLang / vLLM）。

加载方式（环境变量 LOAD_MODE）：
  int8  diffusers 官方 int8 量化 + block 级 offload 配方（默认，48GB / 24–32GB 消费卡）
  bf16  diffusers 官方 BF16 配方 + ComponentsManager 自动 CPU offload（单卡 >=80GB）

接口：
  GET  /healthz
  POST /v1/ref2va   multipart/form-data: prompt, num_frames, seed, images[], videos[], audios[]
"""
import logging
import os
import shutil
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

logging.basicConfig(level=logging.INFO, format="[h3] %(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("h3")

MODEL_PATH = os.environ.get("MODEL_PATH", "/models/MiniMax-H3")
LOAD_MODE = os.environ.get("LOAD_MODE", "int8").lower()
DEVICE = os.environ.get("DEVICE", "cuda")
WORKFLOW = "ref2va"
FPS = 24

_state = {"pipe": None, "lock": threading.Lock()}


def _build_pipe():
    from diffusers import ComponentsManager, ModularPipeline

    if LOAD_MODE == "int8":
        from diffusers import MiniMaxH3Transformer3DModel, TorchAoConfig
        from diffusers.hooks import apply_group_offloading
        from torchao.quantization import Int8WeightOnlyConfig
        from transformers import Qwen3VLForConditionalGeneration
        from transformers import TorchAoConfig as TransformersTorchAoConfig

        pipe = ModularPipeline.from_pretrained(MODEL_PATH, workflow=WORKFLOW)
        pipe.update_components(
            # ref2va 用的是 transformer_ref/，不是 transformer/
            transformer_ref=MiniMaxH3Transformer3DModel.from_pretrained(
                MODEL_PATH,
                subfolder="transformer_ref",
                dtype=torch.bfloat16,
                quantization_config=TorchAoConfig(
                    Int8WeightOnlyConfig(version=2),
                    modules_to_not_convert=[
                        "proj_in", "audio_proj_in", "context_embedder",
                        "time_embedder", "time_proj", "token_refiner",
                        "norm_out", "proj_out", "audio_proj_out",
                    ],
                ),
                # 注意：不要传 low_cpu_mem_usage=False。diffusers 0.43 文档里写了这句是过时笔误，
                # 量化加载时 modeling_utils 会强制要求 low_cpu_mem_usage=True（默认值），传 False 直接抛 ValueError。
            ),
            text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(
                MODEL_PATH,
                subfolder="text_encoder",
                dtype=torch.bfloat16,
                quantization_config=TransformersTorchAoConfig(
                    Int8WeightOnlyConfig(version=2),
                    modules_to_not_convert=[
                        "model.visual", "model.language_model.embed_tokens",
                        "model.language_model.norm", "lm_head",
                    ],
                ),
            ),
        )
        pipe.load_components(dtype=torch.bfloat16)
        pipe.transformer_ref.requires_grad_(False)
        pipe.text_encoder.requires_grad_(False)
        offload = dict(
            onload_device=torch.device(DEVICE),
            offload_device=torch.device("cpu"),
            use_stream=True,
        )
        pipe.transformer_ref.enable_group_offload(
            offload_type="block_level", num_blocks_per_group=1, **offload
        )
        apply_group_offloading(pipe.text_encoder.model, offload_type="leaf_level", **offload)
        pipe.vae.to(DEVICE)
        pipe.audio_vae.to(DEVICE)
        return pipe

    if LOAD_MODE != "bf16":
        raise ValueError(f"未知 LOAD_MODE={LOAD_MODE!r}，可选：bf16 / int8")

    manager = ComponentsManager()
    margin = os.environ.get("MEMORY_RESERVE_MARGIN")
    if margin:
        manager.enable_auto_cpu_offload(device=DEVICE, memory_reserve_margin=margin)
    else:
        manager.enable_auto_cpu_offload(device=DEVICE)

    pipe = ModularPipeline.from_pretrained(
        MODEL_PATH, workflow=WORKFLOW, components_manager=manager
    )
    pipe.load_components(dtype=torch.bfloat16)

    backend = os.environ.get("ATTN_BACKEND")
    if backend:
        pipe.transformer_ref.set_attention_backend(backend)
    return pipe


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("loading MiniMax-H3 (mode=%s, workflow=%s) from %s", LOAD_MODE, WORKFLOW, MODEL_PATH)
    _state["pipe"] = _build_pipe()
    log.info("pipeline ready")
    yield
    _state["pipe"] = None


app = FastAPI(
    title="MiniMax-H3 Ref2VA (diffusers)",
    description="MiniMax-H3 ref2va 工作流（diffusers ModularPipeline + FastAPI）：上传参考图 / 视频 / 音频，生成带音轨的 MP4 视频。详细字段说明见仓库 docs/ref2va.md、docs/healthz.md。",
    lifespan=lifespan,
)


@app.get(
    "/healthz",
    summary="健康检查",
    responses={
        200: {
            "description": "服务状态：status=ok 表示模型已加载、可以调用 /v1/ref2va",
            "content": {
                "application/json": {
                    "example": {
                        "status": "ok",
                        "load_mode": "int8",
                        "gpu": {"name": "NVIDIA GeForce RTX 4090", "mem_total_gb": 48.0},
                    }
                }
            },
        }
    },
)
def healthz():
    gpu = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gpu = {"name": p.name, "mem_total_gb": round(p.total_memory / 2**30, 1)}
    return {
        "status": "ok" if _state["pipe"] is not None else "loading",
        "load_mode": LOAD_MODE,
        "gpu": gpu,
    }


@app.post(
    "/v1/ref2va",
    summary="参考素材生成视频（Ref2VA）",
    # 成功响应是 MP4 文件二进制而不是 JSON：用 FileResponse 作 response_class，Swagger 的 200 就只显示 video/mp4，不会再带一个空的 application/json
    response_class=FileResponse,
    responses={
        200: {
            "description": "生成成功：带音轨的 MP4 视频二进制（24fps）。用 curl -o out.mp4 保存。",
            "content": {
                "video/mp4": {
                    "schema": {"type": "string", "format": "binary"},
                    "example": "<二进制 MP4 数据：文件头含 ftyp，24fps，带音轨>",
                }
            },
            "headers": {
                "Content-Disposition": {
                    "description": 'attachment; filename="<job>.mp4"，<job> 为 32 位随机十六进制任务号',
                    "schema": {"type": "string"},
                }
            },
        },
        400: {
            "description": "参数问题：没传参考文件 / height 与 width 不成对",
            "content": {
                "application/json": {
                    "example": {"detail": "至少上传一个参考文件（images / videos / audios 任意一个）"}
                }
            },
        },
        422: {
            "description": "FastAPI 参数校验失败（如缺 prompt、字段类型不对）",
            "content": {
                "application/json": {
                    "example": {
                        "detail": [
                            {
                                "type": "missing",
                                "loc": ["body", "prompt"],
                                "msg": "Field required",
                                "input": None,
                            }
                        ]
                    }
                }
            },
        },
        500: {
            "description": "生成过程报错（参考素材格式 / 时长不符、显存 / 内存问题等）",
            "content": {
                "application/json": {"example": {"detail": "生成失败: ValueError: ..."}}
            },
        },
        503: {
            "description": "模型还没加载好",
            "content": {
                "application/json": {"example": {"detail": "model is still loading"}}
            },
        },
    },
)
def ref2va(
    prompt: str = Form(...),
    num_frames: int = Form(124),
    seed: int = Form(0),
    height: Optional[int] = Form(None),
    width: Optional[int] = Form(None),
    images: Optional[list[UploadFile]] = File(None),
    videos: Optional[list[UploadFile]] = File(None),
    audios: Optional[list[UploadFile]] = File(None),
):
    pipe = _state["pipe"]
    if pipe is None:
        raise HTTPException(503, "model is still loading")
    if not (images or videos or audios):
        raise HTTPException(400, "至少上传一个参考文件（images / videos / audios 任意一个）")
    if bool(height) != bool(width):
        raise HTTPException(400, "height 和 width 要么都不传，要么都传（32 的倍数）")

    from diffusers.modular_pipelines.minimax_h3 import (
        MiniMaxH3AudioReference,
        MiniMaxH3ImageReference,
        MiniMaxH3VideoReference,
    )
    from diffusers.utils.export_utils import encode_video

    job = uuid.uuid4().hex
    workdir = tempfile.mkdtemp(prefix=f"h3_{job}_")
    refs = []
    try:
        # 顺序：图片 -> 视频 -> 音频；prompt 里按同模态从 1 开始写 <Picture 1> <Video 1> <Audio 1>
        for prefix, files, cls in (
            ("img", images, MiniMaxH3ImageReference),
            ("vid", videos, MiniMaxH3VideoReference),
            ("aud", audios, MiniMaxH3AudioReference),
        ):
            for i, f in enumerate(files or []):
                suffix = os.path.splitext(f.filename or "")[1] or ".bin"
                path = os.path.join(workdir, f"{prefix}_{i}{suffix}")
                with open(path, "wb") as w:
                    w.write(f.file.read())
                refs.append(cls.from_file(path))

        kwargs = dict(
            prompt=prompt,
            references=refs,
            num_frames=num_frames,
            generator=torch.Generator().manual_seed(seed),
            output=["videos", "audio", "sampling_rate"],
        )
        if height and width:
            kwargs["height"], kwargs["width"] = height, width

        out_path = os.path.join(workdir, f"{job}.mp4")
        with _state["lock"]:  # 单卡串行，避免显存打架
            results = pipe(**kwargs)
            encode_video(
                results["videos"][0],
                fps=FPS,
                output_path=out_path,
                audio=results["audio"][0],
                audio_sample_rate=results["sampling_rate"],
            )
        return FileResponse(
            out_path,
            media_type="video/mp4",
            filename=f"{job}.mp4",
            background=BackgroundTask(shutil.rmtree, workdir, ignore_errors=True),
        )
    except HTTPException:
        shutil.rmtree(workdir, ignore_errors=True)
        raise
    except Exception as e:  # noqa: BLE001
        shutil.rmtree(workdir, ignore_errors=True)
        log.exception("ref2va failed")
        raise HTTPException(500, f"生成失败: {type(e).__name__}: {e}")