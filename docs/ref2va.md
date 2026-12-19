# POST /v1/ref2va —— 参考素材生成视频

上传参考图 / 视频 / 音频，用 MiniMax-H3 的 `ref2va` 工作流生成一条带音轨的视频（MP4）。同步接口：请求一直挂着，生成完直接把视频文件返回。

## 基本信息



| 项            | 值                                                                                                 |
| ------------ | ------------------------------------------------------------------------------------------------- |
| 方法           | `POST`                                                                                            |
| 路径           | `/v1/ref2va`                                                                                      |
| Content-Type | `multipart/form-data`                                                                             |
| 成功响应         | `200`，`video/mp4` 二进制（带音轨的 MP4，24fps），响应头 `Content-Disposition: attachment; filename="<job>.mp4"` |
| 耗时           | 同步等待。5 秒视频 + `960×544` 在 48GB 卡 int8 模式下大约几分钟；分辨率越大、帧数越多越慢                                        |

## 请求字段（multipart 表单）



| 字段           | 类型      | 必填    | 默认     | 说明                                                                                                                  |
| ------------ | ------- | ----- | ------ | ------------------------------------------------------------------------------------------------------------------- |
| `prompt`     | string  | **是** | —      | 提示词。用 `<Picture 1>`、`<Video 1>`、`<Audio 1>` 引用参考素材，编号按各自模态的上传顺序从 1 开始。建议写清主体（外观 / 服装）、动作、镜头运动、场景、声音要求               |
| `num_frames` | int     | 否     | `124`  | 生成帧数（24fps）。总时长必须落在 **5–15 秒**；帧数会被向上对齐到 `17n+5` 序列。常用对齐值：`124`≈5.17s、`192`=8s、`243`≈10.1s、`311`≈12.96s、`345`=14.4s |
| `seed`       | int     | 否     | `0`    | 随机种子。同 seed + 同输入同参数，结果可复现                                                                                          |
| `height`     | int     | 否     | 模型默认画布 | 输出高度，必须是 **32 的倍数**；与 `width` 要么都传、要么都不传                                                                            |
| `width`      | int     | 否     | 模型默认画布 | 输出宽度，必须是 **32 的倍数**；与 `height` 成对                                                                                   |
| `images`     | file\[] | 否     | —      | 参考图。多个就重复同名字段（`-F 'images=@a.png' -F 'images=@b.jpg'`），按上传顺序编号 `<Picture 1>`、`<Picture 2>`…                         |
| `videos`     | file\[] | 否     | —      | 参考视频。多个重复同名字段，按顺序编号 `<Video 1>`…；视频本身带音轨会一起当参考                                                                      |
| `audios`     | file\[] | 否     | —      | 参考音频。多个重复同名字段，按顺序编号 `<Audio 1>`…                                                                                    |

至少上传一个参考文件（`images` / `videos` / `audios` 任意一个），否则 400。

### 参考素材的官方约束（模型限制，服务端不拦截，超了可能生成失败或效果差）



* 数量上限：最多 **9 张图 / 3 个视频 / 3 个音频，总共 12 个**。

* 视频、音频每段建议 **2–15 秒**。

* 音频不能单独作为唯一参考，必须同时有至少一张图或一个视频。

* 参考列表是**有顺序的**：服务端拼接顺序固定为 `images` → `videos` → `audios`，各自内部按上传顺序。调换同一组参考的顺序，生成结果会变。

* 参考素材不决定输出几何尺寸（输出尺寸由 `height` / `width` 决定；不传用模型默认画布：短边 768、面积按 768×1344）。

* 模型是 guidance-distilled，没有 `negative_prompt`、`guidance_scale`，也没暴露采样步数。

## 响应

### 200 OK



请求成功时返回的是**二进制 MP4 文件**，不是 JSON。原始 HTTP 响应示例：

```http
HTTP/1.1 200 OK
date: Sat, 19 Dec 2026 04:05:12 GMT
server: uvicorn
content-type: video/mp4
content-disposition: attachment; filename="7c1f0b8e4a5d4d0f9a2b3c4d5e6f7a8b.mp4"
content-length: 6830000

<二进制 MP4 数据：文件头含 ftyp，24fps，带音轨>
```

| 响应头 | 示例值 | 说明 |
| --- | --- | --- |
| `content-type` | `video/mp4` | 响应体是 MP4 视频文件 |
| `content-disposition` | `attachment; filename="7c1f0b8e...f7a8b.mp4"` | `<job>` 为服务端生成的 32 位随机十六进制任务号，工具保存时按这个名字 |
| `content-length` | `6830000` | 视频文件字节数（几 MB 到几十 MB，取决于时长 / 分辨率） |

* Body：MP4 视频文件二进制（24fps，带音轨）；用 `curl -o out.mp4` 直接保存即可。
* 保存后校验：`file out.mp4` 应显示 `ISO Media` / `MP4`，`ls -lh` 一般几 MB 以上。

### 错误



| HTTP  | 场景                                | 响应 body 示例                                                                           |
| ----- | --------------------------------- | ------------------------------------------------------------------------------------ |
| `400` | 没传任何参考文件                          | `{"detail":"至少上传一个参考文件（images / videos / audios 任意一个）"}`                             |
| `400` | `height` / `width` 只传了一个          | `{"detail":"height 和 width 要么都不传，要么都传（32 的倍数）"}`                                     |
| `422` | 缺少 `prompt`，或字段类型不对（FastAPI 参数校验） | `{"detail":[{"type":"missing","loc":["body","prompt"],"msg":"Field required",...}]}` |
| `500` | 生成过程报错（参考素材格式 / 时长不符、显存 / 内存问题等）  | `{"detail":"生成失败: XxxError: ..."}`                                                   |
| `503` | 模型还没加载好                           | `{"detail":"model is still loading"}`                                                |

> 用 
>
> `-o out.mp4`
>
>  保存时，出错响应也会写进 
>
> `out.mp4`
>
>  里。建议用 
>
> `-w '%{http_code}'`
>
>  看状态码，不是 200 就 
>
> `cat out.mp4`
>
>  看报错 JSON。

### 完整报错响应示例（JSON）

所有错误都返回 `application/json`，结构统一为 `{"detail": ...}`：

**400 Bad Request**（没传参考文件 / height、width 不成对）

```http
HTTP/1.1 400 Bad Request
content-type: application/json

{"detail":"至少上传一个参考文件（images / videos / audios 任意一个）"}
```

```json
{"detail":"height 和 width 要么都不传，要么都传（32 的倍数）"}
```

**422 Unprocessable Entity**（缺 `prompt` 或字段类型不对，FastAPI 自动校验）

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

**500 Internal Server Error**（生成过程报错，具体异常看服务端日志）

```json
{"detail":"生成失败: ValueError: ..."}
```

**503 Service Unavailable**（模型还没加载好）

```json
{"detail":"model is still loading"}
```

## curl 示例

> ⚠️ `prompt` 字段必须用 `--form-string`，不要用 `-F`：curl 的 `-F` 如果发现字段值以 `<` 开头（我们的 prompt 都以 `<Picture 1>` 开头），会把它当成“从本地文件读取这个字段的内容”，于是去找一个叫 `Picture 1> ...` 的文件，报 `curl: (26) Failed to open/read local data from file/application`，请求根本发不出去（HTTP 000）。`--form-string` 按字面值发送，没这个问题；图片/视频/音频字段继续用 `-F 'images=@文件'`。Apifox / Postman 的 form-data 没这个规则，不受影响。

### 1. 最少参数：单张参考图



```
curl -sS -X POST http://127.0.0.1:8000/v1/ref2va \
  --form-string 'prompt=<Picture 1> 中的人物对着镜头微笑，自然眨眼，镜头缓慢推近，画面稳定。' \
  -F 'images=@/path/to/ref.png' \
  -o out.mp4 -w 'HTTP %{http_code}，耗时 %{time_total}s\n'
```

### 2. 多模态参考 + 指定 5 秒 / 960×544 / 种子



```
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
  -o out.mp4 -w 'HTTP %{http_code}，耗时 %{time_total}s\n'
```



* 编号约定：`ref.png` → `<Picture 1>`，`ref2.jpg` → `<Picture 2>`，`motion.mp4` → `<Video 1>`，`voice.wav` → `<Audio 1>`。

* 出错了看报错：



```
code=$(curl -sS -o out.mp4 -w '%{http_code}' -X POST http://127.0.0.1:8000/v1/ref2va \
  --form-string 'prompt=<Picture 1> 微笑着眨眼' -F 'images=@ref.png')
[ "$code" = "200" ] || { echo "HTTP $code"; cat out.mp4; echo; }
```

### 3. 从外网调用

把 `http://127.0.0.1:8000` 换成 `http://117.50.191.82:8000`（需安全组放行 8000），`images=@` 换成本地文件路径即可；或者用 SSH 隧道：



```
ssh -N -L 8000:127.0.0.1:8000 root@117.50.191.82
# 另一个终端里照常用 http://127.0.0.1:8000
```

### 4. Python（requests）



```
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
        timeout=(10, 3600),  # 连接 10s，读取最多 1 小时
    )
print(r.status_code)
if r.status_code == 200:
    with open("out.mp4", "wb") as f:
        f.write(r.content)
else:
    print(r.text)
```

多张参考图就往 `files` 里多加几个 `("images", (...))` 元组。

## 服务端行为与调用建议



* **串行**：服务内部有锁，同一时间只跑一个生成请求；并发发多个请求会排队，从上一个结束才开始算时间。客户端超时设长一些（curl 默认不超时，requests 建议把 read timeout 设到 3600 秒）。

* **临时文件**：上传的参考素材和输出 MP4 存在服务端系统临时目录（`/tmp/h3_<job>_*`），响应发完后自动删除；确保 `/tmp` 剩余空间能放下参考素材 + 输出文件。

* **先小后大**：先用 `images=@单张图` + `num_frames=124` + `height=544`、`width=960` 跑通链路（960×544 比默认 768 短边画布每步快约 2.3 倍），再试多参考、大分辨率。

* **想复现**：固定 `seed` + 相同参考素材（顺序一致）+ 相同参数，结果可复现。

* **排错**：500 的详细信息在服务端启动终端日志里（带 traceback），客户端只拿到一行 `detail`。