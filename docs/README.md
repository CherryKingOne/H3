# MiniMax-H3 Ref2VA 接口文档

服务由 `app/server.py` 基于 FastAPI 实现，底层使用 diffusers 的 MiniMax-H3 `ref2va` ModularPipeline（不依赖 SGLang / vLLM）。

## 文档目录

| 接口 | 方法 | 说明 | 文档 |
| --- | --- | --- | --- |
| `/healthz` | GET | 健康检查：模型是否加载完成、GPU 信息 | [healthz.md](./healthz.md) |
| `/v1/ref2va` | POST | 上传参考图 / 视频 / 音频，生成带音轨的 MP4 视频 | [ref2va.md](./ref2va.md) |

## 通用约定

### 服务地址

| 场景 | Base URL | 说明 |
| --- | --- | --- |
| 服务器本机 | `http://127.0.0.1:8000` | 在服务器上直接调用 |
| 外网直连 | `http://117.50.191.82:8000` | 需安全组 / 防火墙放行 TCP 8000 |
| SSH 隧道 | `http://127.0.0.1:8000` | 先执行 `ssh -N -L 8000:127.0.0.1:8000 root@117.50.191.82`，再访问本地 8000 端口 |

### 鉴权

无。服务不校验任何凭证，请勿将 8000 端口长期暴露在公网；远程调用建议使用 SSH 隧道。

### 请求与响应格式

- 业务接口（`POST /v1/ref2va`）请求体为 `multipart/form-data`。
- 成功响应为二进制文件（`video/mp4`）。
- 错误响应统一为 `application/json`，结构为 `{"detail": ...}`。

### 错误响应结构

| 来源 | 状态码 | 结构 | 示例 |
| --- | --- | --- | --- |
| 业务错误 | 400 / 500 / 503 | `{"detail": string}` | `{"detail": "model is still loading"}` |
| 参数校验（FastAPI 自动返回） | 422 | `{"detail": [{type, loc, msg, input, ...}]}` | 见 [ref2va.md](./ref2va.md#33-错误响应) |

### 状态码总表

| 状态码 | 含义 |
| --- | --- |
| 200 | 成功 |
| 400 | 业务参数错误 |
| 422 | 请求字段校验失败 |
| 500 | 生成过程异常 |
| 503 | 模型尚未加载完成 |

### 并发与耗时

- 服务为单进程、单卡，生成请求通过全局互斥锁**串行执行**；前一个请求未结束时，后续请求在服务端排队，没有排队上限，也不返回排队信息。
- 生成耗时为分钟级到数十分钟级，与输出分辨率、帧数正相关。客户端应设置足够长的读取超时（`curl` 默认不超时；`requests` 建议 `timeout=(10, 3600)`）。

### 可用性

- 模型加载约需 10–15 分钟（int8 模式读取约 133 GB 权重并在线量化）；加载期间 uvicorn 尚未监听端口，请求会连接失败。
- 服务端日志出现 `pipeline ready` 后才可调用。
- 健康检查请使用 `GET /healthz`，不要用 `/v1/ref2va` 探活。

### 在线文档

- Swagger UI：`http://<host>:8000/docs`
- OpenAPI JSON：`http://<host>:8000/openapi.json`