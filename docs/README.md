# H3 Ref2VA 接口文档

> 如果你在 **`sglang` 分支**：推理走 SGLang Docker，接口是 SGLang 自带的 `POST /v1/videos`（异步，端口 30010），完整文档见 [sglang.md](./sglang.md)。下面这份是 **`main` 分支** diffusers + FastAPI 服务的接口文档。

服务实现：`app/server.py`（FastAPI）。一个接口一个文档：

| 接口 | 方法 | 文档 | 用途 |
|---|---|---|---|
| `/healthz` | GET | [healthz.md](./healthz.md) | 健康检查，确认模型是否加载完成 |
| `/v1/ref2va` | POST | [ref2va.md](./ref2va.md) | 上传参考图 / 视频 / 音频，生成带音轨的视频（MP4） |

## 通用约定

### 服务地址

| 场景 | Base URL |
|---|---|
| 服务器本机 | `http://127.0.0.1:8000` |
| 外网直连（需安全组 / 防火墙放行 TCP 8000） | `http://117.50.191.82:8000` |
| SSH 隧道（推荐，不暴露端口） | `ssh -N -L 8000:127.0.0.1:8000 root@117.50.191.82` 后在本地访问 `http://127.0.0.1:8000` |

- 服务**没有鉴权**，不要把 8000 端口长期裸露在公网。
- 服务是单进程、单卡，**生成请求串行执行**（内部一把锁），前一个没结束时，后来的请求会排队等待，没有队列上限、也没有排队超时提示。

### 启动与可用时机

模型加载要 10–15 分钟（int8 模式读约 133GB 权重做量化）。加载期间 uvicorn 还没开始监听，请求会连不上；日志出现 `pipeline ready`、`Application startup complete.` 之后才能调用。

### 错误格式

- 业务错误（400 / 500 / 503）：`{"detail": "错误说明"}`
- 参数校验失败（422，FastAPI 自动返回）：`{"detail": [{"type": "...", "loc": ["body", "prompt"], "msg": "..."}]}`

### 在线交互文档

服务启动后自带 Swagger UI：`http://127.0.0.1:8000/docs`，OpenAPI JSON：`http://127.0.0.1:8000/openapi.json`。