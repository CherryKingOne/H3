# GET /v1/files/{filename}

下载或播放生成的 MP4 视频。[查询异步任务](./jobs.md#2-查询任务)得到 `status: "succeeded"` 后，使用返回的 `url`。[同步生成](./ref2va.md)成功后也会返回同样的字段。

## 1. 接口概述

| 项目 | 内容 |
| --- | --- |
| 方法 | `GET` |
| 路径 | `/v1/files/{filename}` |
| 路径参数 | `filename`：输出文件名，格式 `<job_id>.mp4`（`job_id` 为 32 位小写十六进制） |
| 成功响应 | `200 OK`，`video/mp4` 二进制文件 |
| 鉴权 | 无 |

## 2. 请求示例

```bash
# 下载保存
curl -sS -o out.mp4 http://127.0.0.1:8000/v1/files/7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4

# 查看响应头
curl -sS -D - -o /dev/null http://127.0.0.1:8000/v1/files/7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4
```

浏览器打开该 URL 可直接播放（`Content-Disposition: inline`）。

## 3. 响应

### 3.1 成功响应（200 OK）

| 响应头 | 示例值 | 说明 |
| --- | --- | --- |
| `Content-Type` | `video/mp4` | 响应体为 MP4 视频文件（24 fps，带音轨） |
| `Content-Disposition` | `inline; filename="7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4"` | 内联展示，浏览器直接播放 |
| `Content-Length` | `6830000` | 文件字节数 |

响应体：MP4 二进制数据。

### 3.2 错误响应

| 状态码 | 触发条件 | 响应体 |
| --- | --- | --- |
| `404` | 文件名不符合 `<32位十六进制>.mp4` 格式 | `{"detail": "file not found"}` |
| `404` | 文件不存在，或超过 `OUTPUT_TTL_HOURS` 保留期已被清理 | `{"detail": "file not found"}` |

`404 Not Found` 示例：

```json
{"detail": "file not found"}
```

## 4. 说明

- 文件实体保存在服务端 `OUTPUT_DIR`（默认 `<项目根目录>/outputs`）下，默认保留 168 小时（7 天），过期后在服务启动时或后续生成请求时自动删除；可通过环境变量 `OUTPUT_TTL_HOURS` 调整（`<= 0` 不清理）。
- 接口无鉴权，知道文件名即可访问；服务端不做用户隔离。