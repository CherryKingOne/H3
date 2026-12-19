# MiniMax-H3 Ref2VA 接口文档

服务由 `app/server.py` 基于 FastAPI 实现，底层使用 diffusers 的 MiniMax-H3 `ref2va` ModularPipeline（不依赖 SGLang / vLLM）。

## 文档目录

| 接口 | 方法 | 说明 | 文档 |
| --- | --- | --- | --- |
| `/healthz` | GET | 健康检查：模型是否加载完成、GPU 信息 | [healthz.md](./healthz.md) |
| `/v1/jobs` | POST | 异步提交，立即获取任务 ID 和查询链接 | [jobs.md](./jobs.md#1-提交任务) |
| `/v1/jobs/{job_id}` | GET | 查看排队位置、生成阶段、失败原因或下载链接 | [jobs.md](./jobs.md#2-查询任务) |
| `/v1/ref2va` | POST | 同步生成，等到 MP4 可下载时返回 JSON | [ref2va.md](./ref2va.md) |
| `/v1/files/{filename}` | GET | 按 URL 下载 / 播放生成结果（MP4） | [files.md](./files.md) |

## 通用约定

### 服务地址

| 场景 | Base URL | 说明 |
| --- | --- | --- |
| 服务器本机 | `http://127.0.0.1:8000` | 在服务器上直接调用 |
| 外网直连 | `http://117.50.191.82:8000` | 需安全组 / 防火墙放行 TCP 8000 |
| SSH 隧道 | `http://127.0.0.1:8000` | 先执行 `ssh -N -L 8000:127.0.0.1:8000 root@117.50.191.82`，再访问本地 8000 端口 |

查询链接 `status_url` 和下载链接 `url` 默认按请求的 `Host` 头拼接（从外网调就是外网地址，走隧道就是 `127.0.0.1:8000`）。如服务部署在反向代理后，可设置环境变量 `PUBLIC_BASE_URL`（如 `http://117.50.191.82:8000`）固定对外地址。

### 鉴权

无。服务不校验任何凭证，请勿将 8000 端口长期暴露在公网；远程调用建议使用 SSH 隧道。

### 请求与响应格式

- `POST /v1/jobs` 与 `POST /v1/ref2va` 使用相同的 `multipart/form-data` 表单。前者返回任务 ID，后者等待生成完成后返回下载链接。
- `GET /v1/jobs/{job_id}` 返回任务 JSON。查询成功时请查看 `status`，其中 `failed` 表示生成失败，`error` 说明原因。
- `GET /v1/files/{filename}` 成功返回 `video/mp4` 二进制文件。
- `GET /healthz` 返回 `application/json`。
- 错误响应统一为 `application/json`，结构为 `{"detail": ...}`。

### 错误响应结构

| 来源 | 状态码 | 结构 | 示例 |
| --- | --- | --- | --- |
| 业务错误 | 400 / 404 / 429 / 500 / 503 | `{"detail": string}` | `{"detail": "model is still loading"}` |
| 参数校验（FastAPI 自动返回） | 422 | `{"detail": [{type, loc, msg, input, ...}]}` | 见 [ref2va.md](./ref2va.md#33-错误响应) |

### 状态码总表

| 状态码 | 含义 |
| --- | --- |
| 200 | 请求成功 |
| 202 | 任务已入队 |
| 400 | 业务参数错误 |
| 404 | 任务或文件不存在，或已过保留期被清理 |
| 422 | 请求字段校验失败 |
| 429 | 任务数已达上限，稍后再提交 |
| 500 | 生成过程异常 |
| 503 | 模型尚未加载完成 |

### 生成结果存储与保留

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `OUTPUT_DIR` | `<项目根目录>/outputs` | 视频文件为 `<job_id>.mp4`，任务记录位于 `.jobs/` |
| `OUTPUT_TTL_HOURS` | `168` | 视频及成功、失败记录的保留小时数，`<= 0` 表示不清理 |
| `PUBLIC_BASE_URL` | 空 | `status_url` 和 `url` 的前缀，为空时使用请求的 `Host` |
| `MAX_JOBS` | `8` | 提交中、排队中和执行中的任务总数上限 |

### 并发与耗时

- 单进程、单卡运行。两种生成接口共用队列，按入队顺序执行。每个服务进程使用独立的输出目录。
- 单次生成可能耗时数十分钟，建议[提交异步任务](./jobs.md)并保存查询链接。关闭终端后仍可继续查询。同步调用需预留排队和生成时间。

### 可用性

- 模型加载约需 10–15 分钟（int8 模式读取约 133 GB 权重并在线量化）；加载期间 uvicorn 尚未监听端口，请求会连接失败。
- 服务端日志出现 `pipeline ready` 后才可调用。
- 健康检查请使用 `GET /healthz`，不要用 `/v1/ref2va` 探活。

### 在线文档

- Swagger UI：`http://<host>:8000/docs`
- OpenAPI JSON：`http://<host>:8000/openapi.json`