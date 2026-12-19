# POST /v1/ref2va

上传参考图 / 视频 / 音频，调用 MiniMax-H3 `ref2va` 工作流生成一条带音轨的视频（MP4）。同步接口：生成完成后返回 JSON，其中 `url` 指向生成视频的下载 / 播放地址（`GET /v1/files/{filename}`）。

需要先拿到任务 ID 再查进度时，请改用 [POST /v1/jobs](./jobs.md)。两种接口接受相同的表单字段。

## 1. 接口概述

| 项目 | 内容 |
| --- | --- |
| 方法 | `POST` |
| 路径 | `/v1/ref2va` |
| 请求类型 | `multipart/form-data` |
| 成功响应 | `200 OK`，`application/json`，含 `job_id`、`file`、`url`、`size_bytes`、`elapsed_s` |
| 鉴权 | 无 |
| 并发 | 单卡串行执行，后到请求排队等待 |

## 2. 请求

### 2.1 表单字段

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `prompt` | string | 是 | — | 提示词。用 `<Picture 1>`、`<Video 1>`、`<Audio 1>` 引用参考素材，编号按各模态上传顺序从 1 开始。建议写明主体（外观 / 服装）、动作、镜头运动、场景及声音要求 |
| `num_frames` | integer | 否 | `124` | 生成帧数（24 fps），总时长须在 5–15 秒内；非序列值会被向上对齐到 `17n+5` |
| `seed` | integer | 否 | `0` | 随机种子。相同输入、相同参数、相同 seed 时结果可复现 |
| `height` | integer | 否 | 模型默认画布 | 输出高度，须为 32 的倍数；必须与 `width` 同时传或同时不传 |
| `width` | integer | 否 | 模型默认画布 | 输出宽度，须为 32 的倍数；必须与 `height` 同时传或同时不传 |
| `images` | file[] | 否 | — | 参考图。多个文件时重复同名字段上传，按上传顺序编号 `<Picture 1>`、`<Picture 2>`… |
| `videos` | file[] | 否 | — | 参考视频。多个文件时重复同名字段上传，按上传顺序编号 `<Video 1>`…；视频音轨会一并作为参考 |
| `audios` | file[] | 否 | — | 参考音频。多个文件时重复同名字段上传，按上传顺序编号 `<Audio 1>`… |

校验说明：

- `images`、`videos`、`audios` 至少上传一个，否则返回 `400`。
- `height` 与 `width` 不成对时返回 `400`。
- 缺少 `prompt` 或字段类型不合法时由 FastAPI 返回 `422`。

### 2.2 参考素材引用与顺序

- 各模态独立编号，均从 1 开始：`<Picture 1>`、`<Video 1>`、`<Audio 1>`。
- 服务端拼接顺序固定为 `images` → `videos` → `audios`，模态内部按上传顺序。同一组参考调换顺序会影响生成结果。
- 参考素材不决定输出尺寸，输出尺寸仅由 `height` / `width` 决定。

### 2.3 输出时长与分辨率

- 帧率固定 24 fps，时长范围 5–15 秒，帧数按 `17n+5` 向上对齐：

| `num_frames` | 时长 |
| --- | --- |
| 124 | 5.17 s |
| 141 | 5.88 s |
| 158 | 6.58 s |
| 175 | 7.29 s |
| 192 | 8.00 s |
| 226 | 9.42 s |
| 243 | 10.13 s |
| 311 | 12.96 s |
| 345 | 14.38 s |

- `height` / `width` 均须为 32 的倍数。
- 均不传时使用模型默认画布：短边 768，面积上限 768 × 1344（横向 1344 × 768）。
- 竖版 9:16 的 720P 合规尺寸为 `width=736`、`height=1280`（720 不是 32 的倍数，720P 按 736 × 1280 取整）。

### 2.4 模型侧约束

以下为模型本身的限制，服务端不做校验：

- 参考素材上限：图片 9 张、视频 3 段、音频 3 段，合计不超过 12 个。
- 视频、音频每段建议 2–15 秒。
- 音频不能作为唯一参考素材，须至少同时提供一张图片或一段视频。
- 模型为 guidance-distilled，不支持 `negative_prompt`、`guidance_scale`，也未暴露采样步数。

## 3. 响应

### 3.1 状态码

| 状态码 | 含义 | 响应 `Content-Type` |
| --- | --- | --- |
| `200` | 生成成功，返回结果 JSON | `application/json` |
| `400` | 业务参数错误 | `application/json` |
| `422` | 请求字段校验失败（FastAPI） | `application/json` |
| `429` | 队列已满，稍后重新提交 | `application/json` |
| `500` | 生成过程异常 | `application/json` |
| `503` | 模型尚未加载完成 | `application/json` |

### 3.2 成功响应（200 OK）

响应字段：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `job_id` | string | 任务 ID，32 位小写十六进制（`uuid4().hex`） |
| `file` | string | 输出文件名，`<job_id>.mp4` |
| `url` | string | 视频下载 / 播放 URL，默认由请求的 `Host` 拼接，形如 `http://<host>:8000/v1/files/<job_id>.mp4`；设置 `PUBLIC_BASE_URL` 时使用该前缀 |
| `size_bytes` | integer | MP4 文件大小（字节） |
| `elapsed_s` | number | 服务端生成耗时（秒，不含排队时间） |

响应示例：

```json
{
  "job_id": "7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b",
  "file": "7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4",
  "url": "http://127.0.0.1:8000/v1/files/7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4",
  "size_bytes": 6830000,
  "elapsed_s": 1932.4
}
```

原始 HTTP 响应示例：

```http
HTTP/1.1 200 OK
date: Sat, 19 Dec 2026 04:05:12 GMT
server: uvicorn
content-type: application/json
content-length: 214

{"job_id":"7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b","file":"7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4","url":"http://127.0.0.1:8000/v1/files/7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4","size_bytes":6830000,"elapsed_s":1932.4}
```

拿到 `url` 后通过 `GET /v1/files/{filename}` 下载或播放视频，详见 [files.md](./files.md)。

### 3.3 错误响应

错误响应均为 `application/json`：

- 业务错误（400 / 429 / 500 / 503）：`{"detail": "<错误说明>"}`
- 参数校验错误（422）：`{"detail": [{"type": "...", "loc": ["body", "prompt"], "msg": "...", "input": ...}]}`

| 状态码 | 触发条件 | 响应体示例 |
| --- | --- | --- |
| `400` | 未上传任何参考文件 | `{"detail": "至少上传一个参考文件（images / videos / audios 任意一个）"}` |
| `400` | `height` / `width` 只传了一个 | `{"detail": "height 和 width 要么都不传，要么都传（32 的倍数）"}` |
| `422` | 缺少 `prompt` 或字段类型不合法 | 见下方 422 示例 |
| `429` | 提交中、排队中和执行中的任务总数已达 `MAX_JOBS` | `{"detail": "任务队列已满，请稍后重试"}` |
| `500` | 保存任务素材失败 | `{"detail": "保存任务素材失败"}` |
| `500` | 生成阶段异常（素材格式 / 时长不符、显存或内存不足等） | `{"detail": "生成失败: <ExceptionType>: <message>"}` |
| `503` | 模型未加载完成 | `{"detail": "model is still loading"}` |

`422 Unprocessable Entity` 示例（缺少 `prompt`）：

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "prompt"],
      "msg": "Field required",
      "input": null
    }
  ]
}
```

## 4. 调用示例

### 4.1 curl：单张参考图（最少参数）

> `prompt` 字段必须使用 `--form-string`，不能使用 `-F`。curl 的 `-F` 会把以 `<` 开头的字段值解析为“从本地文件读取该字段内容”，导致查找名为 `Picture 1> ...` 的文件并报错 `curl: (26) Failed to open/read local data from file/application`，请求不会发出（HTTP 000）。`--form-string` 按字面值发送；参考文件字段继续使用 `-F 'images=@文件路径'`。

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/ref2va \
  --form-string 'prompt=<Picture 1> 中的人物对着镜头微笑，自然眨眼，镜头缓慢推近，画面稳定。' \
  -F 'images=@/path/to/ref.png' \
  -o sync-result.json \
  -w 'HTTP %{http_code}，耗时 %{time_total}s\n'

# 查看结果 JSON
cat sync-result.json
```

生成成功后，`sync-result.json` 形如：

```json
{"job_id":"7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b","file":"7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4","url":"http://127.0.0.1:8000/v1/files/7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4","size_bytes":6830000,"elapsed_s":1932.4}
```

用返回的 `url` 下载视频：

```bash
url=$(python3 -c 'import json; print(json.load(open("sync-result.json"))["url"])')
curl -sS -o out.mp4 "$url"
file out.mp4   # 应显示 ISO Media / MP4
```

### 4.2 curl：竖版 9:16（736 × 1280）

```bash
curl -sS -X POST http://117.50.191.82:8000/v1/ref2va \
  --form-string 'prompt=<Picture 1> 中的人物对着镜头微笑，自然眨眼，镜头缓慢推近。' \
  -F 'images=@人物.png' \
  -F 'height=1280' \
  -F 'width=736' \
  -o sync-result.json \
  -w 'HTTP %{http_code}，耗时 %{time_total}s\n'

cat sync-result.json
url=$(python3 -c 'import json; print(json.load(open("sync-result.json"))["url"])')
curl -sS -o ref2va_9x16.mp4 "$url"
```

### 4.3 curl：多模态参考 + 指定时长、分辨率、seed

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/ref2va \
  --form-string 'prompt=<Picture 1> 中的人物跟随 <Video 1> 的动作节奏做相同手势，口型对齐 <Audio 1> 的人声，中景，画面稳定。' \
  -F 'num_frames=124' \
  -F 'seed=3101' \
  -F 'height=544' \
  -F 'width=960' \
  -F 'images=@ref.png' \
  -F 'images=@ref2.jpg' \
  -F 'videos=@motion.mp4' \
  -F 'audios=@voice.wav' \
  -o sync-result.json \
  -w 'HTTP %{http_code}，耗时 %{time_total}s\n'
```

编号对应关系：`ref.png` → `<Picture 1>`，`ref2.jpg` → `<Picture 2>`，`motion.mp4` → `<Video 1>`，`voice.wav` → `<Audio 1>`。

### 4.4 外网调用与 SSH 隧道

- 外网直连：将 `http://127.0.0.1:8000` 替换为 `http://117.50.191.82:8000`（需放行 TCP 8000），`images=@` 使用本地文件路径。
- SSH 隧道（不暴露公网端口）：

```bash
ssh -N -L 8000:127.0.0.1:8000 root@117.50.191.82
# 另一个终端中照常访问 http://127.0.0.1:8000
```

### 4.5 Python（requests）

```python
import requests

url = "http://127.0.0.1:8000/v1/ref2va"
with open("ref.png", "rb") as img:
    r = requests.post(
        url,
        data={
            "prompt": "<Picture 1> 中的人物对着镜头微笑，镜头缓慢推近。",
            "num_frames": "124",
            "seed": "3101",
            "height": "544",
            "width": "960",
        },
        files=[("images", ("ref.png", img, "image/png"))],
        timeout=(10, 3600),  # 连接 10 秒，生成读取最长 1 小时
    )

if r.status_code != 200:
    raise RuntimeError(f"HTTP {r.status_code}: {r.text}")

info = r.json()
print(info)

video = requests.get(info["url"], timeout=(10, 300))
video.raise_for_status()
with open("out.mp4", "wb") as f:
    f.write(video.content)
```

多张参考图在 `files` 中追加多个 `("images", (文件名, 文件对象, MIME))` 元组。

### 4.6 curl 错误检查

```bash
code=$(curl -sS -o sync-result.json -w '%{http_code}' -X POST http://127.0.0.1:8000/v1/ref2va \
  --form-string 'prompt=<Picture 1> 微笑着眨眼' \
  -F 'images=@ref.png')
if [ "$code" != "200" ]; then echo "HTTP $code"; cat sync-result.json; echo; fi
```

## 5. 服务端行为与调用建议

- **结果持久化**：生成完成后 MP4 从临时目录移动到 `OUTPUT_DIR`（默认 `<项目根目录>/outputs/<job_id>.mp4`），返回的 `url` 可立即下载；超过 `OUTPUT_TTL_HOURS`（默认 168 小时）的文件在服务启动或后续生成请求时自动清理，`OUTPUT_TTL_HOURS<=0` 关闭清理。
- **URL 前缀**：默认按请求的 `Host` 生成；若通过反向代理访问或需要固定外网地址，设置环境变量 `PUBLIC_BASE_URL`（如 `http://117.50.191.82:8000`）。
- **串行执行**：同步和异步任务按入队顺序逐个执行。`elapsed_s` 不含排队等待。同步调用应为排队和生成预留充足时间。
- **耗时参考**：与画布面积、帧数正相关。实测 48 GB RTX 4090、int8 模式、默认画布、124 帧约 32 分钟；官方说明 960 × 544 每步约比 1344 × 768 快 2.3 倍。建议先以单张图 + `num_frames=124` + `height=544` + `width=960` 跑通链路，再增加参考素材和分辨率。
- **临时文件**：服务端将临时素材保存在 `OUTPUT_DIR/.jobs/` 中，任务结束后自动清理。请为排队中的素材和生成的 MP4 预留空间。
- **结果复现**：固定 `seed`，保持参考素材内容、上传顺序和全部参数一致，可复现结果。
- **排错**：`500` 的详细 traceback 仅记录在服务端日志（`run_local.log`），客户端只收到一行 `detail`。