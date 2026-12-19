"""MiniMax-H3 Ref2VA 本地部署服务（纯 diffusers，不使用 SGLang / vLLM）。

加载方式（环境变量 LOAD_MODE）：
  int8  diffusers 官方 int8 量化 + block 级 offload 配方（默认，48GB / 24–32GB 消费卡）
  bf16  diffusers 官方 BF16 配方 + ComponentsManager 自动 CPU offload（单卡 >=80GB）

接口：
  GET  /healthz
  POST /v1/jobs            上传参考素材，返回任务 ID 和查询地址
  GET  /v1/jobs/{job_id}   查询进度、错误或下载地址
  POST /v1/ref2va          兼容同步调用，等待同一队列中的任务完成
  GET  /v1/files/{name}    下载 / 播放生成结果（MP4）
"""
import asyncio
import logging
import os
from concurrent.futures import Future
from contextlib import asynccontextmanager
from functools import partial
from queue import Full
from typing import Annotated, Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .jobs import JobQueue, Task, reserve_output

logging.basicConfig(level=logging.INFO, format="[h3] %(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("h3")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.environ.get("MODEL_PATH", "/models/MiniMax-H3")
LOAD_MODE = os.environ.get("LOAD_MODE", "int8").lower()
DEVICE = os.environ.get("DEVICE", "cuda")
WORKFLOW = "ref2va"
FPS = 24

OUTPUT_DIR = os.path.abspath(os.environ.get("OUTPUT_DIR", os.path.join(ROOT_DIR, "outputs")))
OUTPUT_TTL_HOURS = float(os.environ.get("OUTPUT_TTL_HOURS", "168"))  # <=0 表示不清理
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "").rstrip("/")  # 为空时按请求的 Host 生成 URL
MAX_JOBS = int(os.environ.get("MAX_JOBS", "8"))


class JobAccepted(BaseModel):
    job_id: str = Field(description="任务 ID，32 位十六进制")
    status: Literal["queued"] = "queued"
    status_url: str = Field(description="查询任务状态的地址")


class JobStatus(BaseModel):
    job_id: str
    status_url: str
    status: Literal["queued", "running", "succeeded", "failed"]
    queue_position: int | None = Field(None, description="等待队列中的位置，从 1 开始")
    stage: Literal["preparing", "generating", "encoding"] | None = Field(
        None, description="准备素材、模型生成（含解码）或 MP4 编码"
    )
    elapsed_s: float | None = Field(None, description="从开始执行起的秒数，不含排队")
    file: str | None = None
    url: str | None = Field(None, description="成功后可直接下载或播放的地址")
    size_bytes: int | None = None
    error: str | None = Field(None, description="任务失败原因")


class Ref2vaResponse(BaseModel):
    job_id: str = Field(description="任务 ID，32 位十六进制")
    file: str = Field(description="输出文件名：<job_id>.mp4")
    url: str = Field(description="视频下载 / 播放 URL")
    size_bytes: int = Field(description="MP4 文件大小（字节）")
    elapsed_s: float = Field(description="服务端生成耗时（秒，不含排队）")


def _build_pipe():
    import torch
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
        offload = {
            "onload_device": torch.device(DEVICE),
            "offload_device": torch.device("cpu"),
            "use_stream": True,
        }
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


def _generate(pipe, task: Task, set_stage):
    import torch
    from diffusers.modular_pipelines.minimax_h3 import (
        MiniMaxH3AudioReference,
        MiniMaxH3ImageReference,
        MiniMaxH3VideoReference,
    )
    from diffusers.utils.export_utils import encode_video

    loaders = {"img": MiniMaxH3ImageReference, "vid": MiniMaxH3VideoReference, "aud": MiniMaxH3AudioReference}
    refs = [loaders[kind].from_file(str(path)) for kind, path in task.references]
    params = task.params.copy()
    generator = torch.Generator().manual_seed(params.pop("seed"))
    set_stage("generating")
    results = pipe(
        **params, references=refs, generator=generator, output=["videos", "audio", "sampling_rate"]
    )
    set_stage("encoding")
    encode_video(
        results["videos"][0],
        fps=FPS,
        output_path=str(task.workdir / f"{task.job_id}.mp4"),
        audio=results["audio"][0],
        audio_sample_rate=results["sampling_rate"],
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    with reserve_output(OUTPUT_DIR):
        log.info("loading MiniMax-H3 (mode=%s, workflow=%s) from %s", LOAD_MODE, WORKFLOW, MODEL_PATH)
        pipe = _build_pipe()
        jobs = JobQueue(OUTPUT_DIR, OUTPUT_TTL_HOURS, MAX_JOBS, partial(_generate, pipe))
        app.state.jobs = jobs
        log.info("pipeline ready (outputs -> %s)", OUTPUT_DIR)
        try:
            yield
        finally:
            app.state.jobs = None
            jobs.close()


app = FastAPI(
    title="MiniMax-H3 Ref2VA (diffusers)",
    description=(
        "MiniMax-H3 ref2va 工作流（diffusers ModularPipeline + FastAPI）：上传参考图 / 视频 / 音频，"
        "通过 POST /v1/jobs 获取任务 ID，GET /v1/jobs/{job_id} 查询状态及 MP4 下载地址。"
    ),
    lifespan=lifespan,
)


@app.get(
    "/healthz",
    summary="健康检查",
    responses={
        200: {
            "description": "服务状态：status=ok 表示模型已加载、可以提交任务",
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
    import torch

    gpu = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gpu = {"name": p.name, "mem_total_gb": round(p.total_memory / 2**30, 1)}
    return {
        "status": "ok" if getattr(app.state, "jobs", None) is not None else "loading",
        "load_mode": LOAD_MODE,
        "gpu": gpu,
    }


def _base_url(request: Request) -> str:
    return PUBLIC_BASE_URL or str(request.base_url).rstrip("/")


def _submit(
    request: Request,
    prompt: Annotated[str, Form()],
    num_frames: Annotated[int, Form()] = 124,
    seed: Annotated[int, Form()] = 0,
    height: Annotated[int | None, Form()] = None,
    width: Annotated[int | None, Form()] = None,
    images: Annotated[list[UploadFile] | None, File()] = None,
    videos: Annotated[list[UploadFile] | None, File()] = None,
    audios: Annotated[list[UploadFile] | None, File()] = None,
):
    jobs = getattr(request.app.state, "jobs", None)
    if jobs is None:
        raise HTTPException(503, "model is still loading")
    if not (images or videos or audios):
        raise HTTPException(400, "至少上传一个参考文件（images / videos / audios 任意一个）")
    if (height is None) != (width is None):
        raise HTTPException(400, "height 和 width 要么都不传，要么都传（32 的倍数）")

    params = {"prompt": prompt, "num_frames": num_frames, "seed": seed}
    if height is not None:
        params.update(height=height, width=width)
    uploads = []
    # 每种参考素材单独编号，传给模型时维持图片、视频、音频的顺序。
    for kind, files in (("img", images), ("vid", videos), ("aud", audios)):
        for i, upload in enumerate(files or []):
            suffix = os.path.splitext(upload.filename or "")[1] or ".bin"
            uploads.append((kind, f"{kind}_{i}{suffix}", upload.file))
    try:
        return jobs.submit(params, uploads)
    except Full:
        raise HTTPException(429, "任务队列已满，请稍后重试") from None
    except OSError:
        log.exception("保存任务素材失败")
        raise HTTPException(500, "保存任务素材失败") from None


Submission = Annotated[tuple[str, Future], Depends(_submit)]


@app.post(
    "/v1/jobs",
    status_code=202,
    summary="提交 Ref2VA 任务，上传后立即返回查询地址",
    response_model=JobAccepted,
    responses={
        400: {"description": "缺少参考素材或只提供了一个尺寸"},
        429: {"description": "任务队列已满，请稍后重试"},
        500: {"description": "保存任务素材失败"},
        503: {"description": "模型尚未就绪"},
    },
)
async def create_job(request: Request, response: Response, submission: Submission):
    job_id, _ = submission
    status_url = f"{_base_url(request)}/v1/jobs/{job_id}"
    response.headers["Location"] = status_url
    return JobAccepted(job_id=job_id, status_url=status_url)


@app.get(
    "/v1/jobs/{job_id}",
    summary="查询排队位置、生成阶段、失败原因或完成后的下载地址",
    response_model=JobStatus,
    response_model_exclude_none=True,
    responses={404: {"description": "任务不存在或已过期"}},
)
def get_job(job_id: str, request: Request, response: Response):
    result = request.app.state.jobs.status(job_id)
    if result is None:
        raise HTTPException(404, "job not found")
    base = _base_url(request)
    response.headers["Cache-Control"] = "no-store"
    if result["status"] == "succeeded":
        result["url"] = f"{base}/v1/files/{result['file']}"
    return JobStatus(job_id=job_id, status_url=f"{base}/v1/jobs/{job_id}", **result)


@app.post(
    "/v1/ref2va",
    summary="同步生成视频（兼容旧调用，长任务建议用 POST /v1/jobs）",
    response_model=Ref2vaResponse,
    responses={
        200: {
            "description": "生成成功：返回 JSON，`url` 为生成视频的下载 / 播放地址",
            "content": {
                "application/json": {
                    "example": {
                        "job_id": "7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b",
                        "file": "7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4",
                        "url": "http://127.0.0.1:8000/v1/files/7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4",
                        "size_bytes": 6830000,
                        "elapsed_s": 1932.4,
                    }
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
        429: {"description": "任务队列已满，请稍后重试"},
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
async def ref2va(request: Request, submission: Submission):
    job_id, future = submission
    # 兼容旧客户端。断开长连接不会取消已提交的任务，也不占用处理查询的线程。
    result = await asyncio.shield(asyncio.wrap_future(future))
    if result["status"] == "failed":
        raise HTTPException(500, f"生成失败: {result['error']}")
    return Ref2vaResponse(
        job_id=job_id,
        file=result["file"],
        url=f"{_base_url(request)}/v1/files/{result['file']}",
        size_bytes=result["size_bytes"],
        elapsed_s=result["elapsed_s"],
    )


@app.get(
    "/v1/files/{filename}",
    summary="下载生成结果（MP4）",
    response_class=FileResponse,
    responses={
        200: {
            "description": "MP4 视频文件（24 fps，带音轨），浏览器打开可直接播放",
            "content": {
                "video/mp4": {
                    "schema": {"type": "string", "format": "binary"},
                    "example": "<二进制 MP4 数据>",
                }
            },
        },
        404: {
            "description": "文件不存在或已过保留期被清理",
            "content": {"application/json": {"example": {"detail": "file not found"}}},
        },
    },
)
def get_file(filename: str, request: Request):
    path = request.app.state.jobs.video_path(filename)
    if path is None:
        raise HTTPException(404, "file not found")
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=filename,
        content_disposition_type="inline",
    )
