# GET /healthz —— 健康检查

检查服务是否已经加载完模型、能不能接生成请求。

## 请求

| 项 | 值 |
|---|---|
| 方法 | `GET` |
| 路径 | `/healthz` |
| 参数 | 无（无 query、无 body） |

```bash
curl -s http://127.0.0.1:8000/healthz
```

## 响应 200（`application/json`）

| 字段 | 类型 | 说明 |
|---|---|---|
| `status` | string | `ok` = 模型已加载，可以调用 `/v1/ref2va`；`loading` = 模型还没加载好 |
| `load_mode` | string | 加载模式：`int8`（默认，48GB 卡）或 `bf16` |
| `gpu` | object \| null | 显卡信息；`torch.cuda` 不可用时为 `null` |
| `gpu.name` | string | 显卡型号，如 `NVIDIA GeForce RTX 4090` |
| `gpu.mem_total_gb` | number | 显存总量（GB），如 `48.0` |

示例：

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

## 说明

- 模型加载阶段（10–15 分钟）uvicorn 还没开始接受连接，curl 会连接失败或超时，这是正常的；日志出现 `pipeline ready` 后就会返回 `ok`。
- 探活只用这个接口，不要用 `/v1/ref2va` 探活（一次要几分钟，还占着显卡）。
- 脚本里探活：

```bash
curl -fsS -m 5 http://127.0.0.1:8000/healthz | grep -q '"status":"ok"' && echo UP || echo DOWN
```