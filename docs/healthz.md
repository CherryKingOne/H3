# GET /healthz

健康检查接口。返回服务是否已加载完模型，以及 GPU 基本信息。查看单个任务的进度请用 [GET /v1/jobs/{job_id}](./jobs.md#2-查询任务)。

## 1. 接口概述

| 项目 | 内容 |
| --- | --- |
| 方法 | `GET` |
| 路径 | `/healthz` |
| 请求参数 | 无（无路径参数、查询参数、请求体） |
| 成功响应 | `200 OK`，`application/json` |
| 鉴权 | 无 |

## 2. 请求示例

```bash
curl -sS http://127.0.0.1:8000/healthz
```

## 3. 响应

### 3.1 响应字段

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `status` | string | 服务状态：`ok` 表示模型已加载、可调用 `/v1/jobs` 或 `/v1/ref2va`；`loading` 表示模型未就绪 |
| `load_mode` | string | 加载模式：`int8` 或 `bf16` |
| `gpu` | object \| null | GPU 信息；`torch.cuda.is_available()` 为 `false` 时为 `null` |
| `gpu.name` | string | GPU 型号 |
| `gpu.mem_total_gb` | number | 显存总量（GiB，保留 1 位小数） |

### 3.2 响应示例

`200 OK`

```json
{
  "status": "ok",
  "load_mode": "int8",
  "gpu": {
    "name": "NVIDIA GeForce RTX 4090",
    "mem_total_gb": 48.0
  }
}
```

## 4. 说明

- 模型加载期间（约 10–15 分钟）uvicorn 尚未监听端口，请求会连接失败；服务端日志出现 `pipeline ready` 后返回 `ok`。
- 本接口无副作用，可用于监控探活：

```bash
curl -fsS -m 5 http://127.0.0.1:8000/healthz | grep -q '"status":"ok"' && echo UP || echo DOWN
```