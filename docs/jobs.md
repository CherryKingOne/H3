# 异步视频任务

把 `curl` 命令中的 `/v1/ref2va` 改为 `/v1/jobs`，保留原来的[表单字段](./ref2va.md#21-表单字段)。收到任务 ID 后，即使关掉终端也能继续查询。请只提交一次，每次重新提交都会新建任务。

## 1. 提交任务

`POST /v1/jobs` 接受 `multipart/form-data`。在 Mac 上进入 `人物.png` 所在目录，设置服务地址。通过 SSH 隧道访问时，改用 `http://127.0.0.1:8000`。

```bash
base=http://117.50.191.82:8000
curl -sS "$base/v1/jobs" \
  --form-string 'prompt=<Picture 1> 中的人物对着镜头微笑，自然眨眼，镜头缓慢推近。' \
  -F 'images=@人物.png' \
  -F 'height=1280' -F 'width=736' \
  -o job.json -w 'HTTP %{http_code}\n' && cat job.json
```

上传并成功入队后返回 **HTTP 202 Accepted**。响应头 `Location` 与 `status_url` 相同。提交下一个任务前，请另存当前的 `job.json` 或记下 `job_id`。

```json
{
  "job_id": "7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b",
  "status": "queued",
  "status_url": "http://117.50.191.82:8000/v1/jobs/7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b"
}
```

如果返回 `400` 或 `422`，按 `detail` 修正表单。`429` 表示任务数已达上限，稍后再提交。`500` 表示保存任务素材失败，`503` 表示模型尚未就绪。

## 2. 查询任务

在浏览器打开 `status_url`，刷新即可查看最新 JSON。也可以在终端进入 `job.json` 所在目录，随时重复执行下面两行。

```bash
status_url=$(python3 -c 'import json; print(json.load(open("job.json"))["status_url"])')
curl -sS "$status_url" | python3 -m json.tool
```

只有任务 ID 时，直接请求 `GET /v1/jobs/{job_id}`。将示例 ID 换成实际的 32 位小写十六进制 ID。

```bash
curl -sS http://117.50.191.82:8000/v1/jobs/7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b
```

查到任务即返回 **HTTP 200**。根据 JSON 中的 `status` 判断生成结果。未知或已过期的任务返回 `404` 和 `{"detail":"job not found"}`。

| `status` | 含义 | 除 `job_id`、`status`、`status_url` 外的字段 |
| --- | --- | --- |
| `queued` | 正在排队 | `queue_position` 从 1 开始，不计正在执行的任务 |
| `running` | 正在执行 | `stage` 为当前阶段，`elapsed_s` 为已执行秒数，不含排队 |
| `succeeded` | 视频可下载 | `url`、`file`、`size_bytes`、`elapsed_s` |
| `failed` | 任务失败，已停止 | `error` 说明原因，已执行的任务还可能返回 `elapsed_s` |

执行依次经过 `preparing`（准备素材）、`generating`（模型去噪和音视频解码）、`encoding`（编码 MP4）。日志中的 `49/49` 表示去噪完成，解码期间仍显示 `generating`。如需自动查询，建议每隔 10–30 秒查询一次，遇到 `succeeded` 或 `failed` 即停止。

生成成功的响应示例

```json
{
  "job_id": "7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b",
  "status": "succeeded",
  "status_url": "http://117.50.191.82:8000/v1/jobs/7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b",
  "file": "7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4",
  "url": "http://117.50.191.82:8000/v1/files/7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4",
  "size_bytes": 6830000,
  "elapsed_s": 1932.4
}
```

## 3. 下载视频

成功后，在浏览器打开 `url` 即可播放。也可以在保存了 `job.json` 的目录执行以下命令，按任务 ID 保存 MP4。

```bash
status_url=$(python3 -c 'import json; print(json.load(open("job.json"))["status_url"])')
url=$(curl -fsS "$status_url" | python3 -c '
import json, sys
job = json.load(sys.stdin)
if job["status"] != "succeeded":
    sys.exit(job.get("error") or job["status"])
print(job["url"])
') && curl -fS -O "$url"
```

## 4. 队列与保留期

- 异步和[同步生成](./ref2va.md)共用一个队列，按入队顺序逐个执行。`MAX_JOBS` 默认为 8，计入提交中、排队中和执行中的任务。
- 每个服务进程使用独立的 `OUTPUT_DIR`。服务端将视频保存为 `<job_id>.mp4`，将任务记录和临时素材保存在 `OUTPUT_DIR/.jobs/`，任务成功或失败后清理临时素材。
- 重启后使用同一输出目录，成功和失败记录仍可查询。重启时未完成的任务会标记为失败，需要重新提交。升级前的视频可用文件名去掉 `.mp4` 后的 ID 查询，缺少任务记录时不返回 `elapsed_s`。
- 视频、成功及失败记录默认保留 168 小时，可通过 `OUTPUT_TTL_HOURS` 调整。设置为 0 或负值关闭清理。
- 服务无鉴权。持有任务 ID 的人可以查询状态并下载成品，请妥善保管 ID 和链接。
