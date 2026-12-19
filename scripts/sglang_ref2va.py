#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SGLang 分支的 Ref2VA 小客户端：向 SGLang `/v1/videos` 提交请求，轮询到完成并下载 mp4。

只用 Python 标准库（宿主机的 python3 就能跑，不需要进容器、不需要 jq）。

示例：
  python3 scripts/sglang_ref2va.py \
    --prompt '<Picture 1> 中的人物对着镜头微笑，镜头缓慢推近，画面稳定。' \
    --image "/data/docker/H3/人物.png" \
    --seconds 5 --seed 3101 \
    -o ref2va_sglang.mp4

流程（和 SGLang v0.5.19 文档一致）：
  1. 把参考文件复制到宿主机 MEDIA_DIR（默认 /data/MINIMAX-H3/media）；
     这个目录通过 docker run -v 挂进容器到 /data/minimax-h3（只读）。
  2. POST /v1/videos，conditions[].uri 写成 file:///data/minimax-h3/<文件名>，由容器里的 SGLang 读取。
  3. 轮询 GET /v1/videos/{id} 直到 status=completed（failed 则报错退出）。
  4. GET /v1/videos/{id}/content 下载 mp4。

提示词里的素材标签按“同模态”从 1 开始编号：
  第 1 张图 = <Picture 1>，第 1 个视频 = <Video 1>，第 1 段音频 = <Audio 1>。
"""
import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

# 不走环境变量里的 http_proxy：请求的是 127.0.0.1 的 SGLang，走代理反而会失败
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def die(msg):
    print(f"[错误] {msg}", file=sys.stderr)
    raise SystemExit(1)


def http_json(url, payload=None, timeout=300):
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if payload is not None else "GET",
    )
    try:
        with OPENER.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        die(f"{url} 返回 HTTP {e.code}: {detail[:1500]}")
    except urllib.error.URLError as e:
        die(f"连不上 {url}：{e.reason}（SGLang 启动好了吗？用 bash scripts/run_sglang.sh status 看看）")
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        die(f"{url} 返回的不是 JSON：{body[:500]}")


def stage(src, media_dir, container_media_dir, kind, index):
    """把参考文件复制到挂载给容器的 media 目录，返回容器内可读的 file:// URI。"""
    if not os.path.isfile(src):
        die(f"参考文件不存在：{src}")
    try:
        os.makedirs(media_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d%H%M%S")
        base = os.path.basename(src).replace(" ", "_")
        name = f"{stamp}_{kind}{index}_{base}"
        dst = os.path.join(media_dir, name)
        shutil.copy2(src, dst)
    except OSError as e:
        die(f"复制参考文件到 MEDIA_DIR（{media_dir}）失败：{e}；用 --media-dir 指定可写目录，且它要挂载到容器 {container_media_dir}")
    uri_path = f"{container_media_dir.rstrip('/')}/{name}"
    return "file://" + urllib.parse.quote(uri_path), dst


def main():
    ap = argparse.ArgumentParser(
        description="SGLang /v1/videos Ref2VA 客户端（MiniMax-H3，v0.5.19）",
    )
    ap.add_argument("--prompt", required=True, help="提示词；用 <Picture 1> / <Video 1> / <Audio 1> 引用参考素材")
    ap.add_argument("-i", "--image", action="append", default=[], help="参考图片，可多次传，按顺序对应 <Picture 1..N>")
    ap.add_argument("-v", "--video", action="append", default=[], help="参考视频（纯画面），可多次传，按顺序对应 <Video 1..N>")
    ap.add_argument("--video-audio", action="append", default=[], help="带音频的参考视频（condition type=video_audio），可多次传")
    ap.add_argument("-a", "--audio", action="append", default=[], help="参考音频，可多次传，按顺序对应 <Audio 1..N>")
    ap.add_argument("--seconds", type=int, default=5, help="时长秒数，4–15（默认 5）")
    ap.add_argument("--steps", type=int, default=50, help="去噪步数（默认 50；越少越快，画质会降）")
    ap.add_argument("--seed", type=int, default=3101, help="随机种子（默认 3101）")
    ap.add_argument("--short-edge", type=int, default=768, help="输出画布短边像素（默认 768）")
    ap.add_argument("--aspect-ratio", default="auto", help='画幅：auto / "16:9" / "9:16" / "1:1" 等（默认 auto；ref2va 下 auto 走 16:9 兜底）')
    ap.add_argument("--flow-shift", type=float, default=12.0, help="视频 flow shift（默认 12.0）")
    ap.add_argument("--audio-flow-shift", type=float, default=3.0, help="音频 flow shift（默认 3.0）")
    ap.add_argument("--server", default=os.environ.get("SGLANG_URL", "http://127.0.0.1:30010"), help="SGLang 地址（默认 http://127.0.0.1:30010）")
    ap.add_argument("--media-dir", default=os.environ.get("MEDIA_DIR", "/data/MINIMAX-H3/media"), help="宿主机媒体目录（要挂进容器）")
    ap.add_argument("--container-media-dir", default=os.environ.get("CONTAINER_MEDIA_DIR", "/data/minimax-h3"), help="媒体目录在容器里的路径")
    ap.add_argument("-o", "--output", default="sglang_ref2va.mp4", help="输出 mp4 路径（默认 sglang_ref2va.mp4）")
    ap.add_argument("--timeout", type=int, default=3600, help="最长等待秒数（默认 3600）")
    ap.add_argument("--poll-interval", type=float, default=2.0, help="轮询间隔秒数（默认 2）")
    args = ap.parse_args()

    if not 4 <= args.seconds <= 15:
        die("--seconds 要在 4 到 15 之间（MiniMax-H3 的时长范围）")
    if not (args.image or args.video or args.video_audio or args.audio):
        die("Ref2VA 至少需要一个参考素材：--image / --video / --video-audio / --audio")

    conditions = []
    for idx, src in enumerate(args.image, 1):
        uri, dst = stage(src, args.media_dir, args.container_media_dir, "img", idx)
        conditions.append({"type": "image", "uri": uri, "role": "reference"})
        print(f"[素材] 图片 {idx}：{src} -> {dst}")
    for idx, src in enumerate(args.video, 1):
        uri, dst = stage(src, args.media_dir, args.container_media_dir, "vid", idx)
        conditions.append({"type": "video", "uri": uri, "role": "reference"})
        print(f"[素材] 视频 {idx}：{src} -> {dst}")
    for idx, src in enumerate(args.video_audio, 1):
        uri, dst = stage(src, args.media_dir, args.container_media_dir, "vida", idx)
        conditions.append({"type": "video_audio", "uri": uri, "role": "reference"})
        print(f"[素材] 带音频视频 {idx}：{src} -> {dst}")
    for idx, src in enumerate(args.audio, 1):
        uri, dst = stage(src, args.media_dir, args.container_media_dir, "aud", idx)
        conditions.append({"type": "audio", "uri": uri, "role": "reference"})
        print(f"[素材] 音频 {idx}：{src} -> {dst}")

    if not any(tag in args.prompt for tag in ("<Picture", "<Video", "<Audio")):
        print("[提示] prompt 里没有 <Picture N> / <Video N> / <Audio N> 标签，模型可能不会引用参考素材。")

    payload = {
        "model": "MiniMaxAI/MiniMax-H3",
        "prompt": args.prompt,
        "seconds": args.seconds,
        "task": "ref2va",
        "conditions": conditions,
        "target": {
            "short_edge": args.short_edge,
            "aspect_ratio": args.aspect_ratio,
            "duration_seconds": float(args.seconds),
        },
        "num_outputs_per_prompt": 1,
        "num_inference_steps": args.steps,
        "flow_shift": args.flow_shift,
        "audio_flow_shift": args.audio_flow_shift,
        "seed": args.seed,
    }

    base = args.server.rstrip("/")
    print(f"[提交] POST {base}/v1/videos（task=ref2va, {args.seconds}s, {args.steps} steps, seed={args.seed}）")
    job = http_json(base + "/v1/videos", payload)
    video_id = job.get("id")
    if not video_id:
        die(f"返回里没有 id：{json.dumps(job, ensure_ascii=False)[:800]}")
    print(f"[任务] id={video_id} status={job.get('status', '?')}")

    started = time.time()
    last_status = None
    info = job
    while True:
        if time.time() - started > args.timeout:
            die(f"等了 {args.timeout}s 还没完成（任务 id={video_id}），可稍后手动查 {base}/v1/videos/{video_id}")
        info = http_json(f"{base}/v1/videos/{urllib.parse.quote(video_id, safe='')}")
        status = info.get("status", "")
        if status != last_status:
            progress = info.get("progress")
            print(f"[状态] {status}（progress={progress}，已等 {int(time.time() - started)}s）")
            last_status = status
        if status == "completed":
            break
        if status == "failed":
            detail = info.get("error") or info
            die(f"生成失败：{json.dumps(detail, ensure_ascii=False)[:1500]}")
        time.sleep(args.poll_interval)

    content_url = f"{base}/v1/videos/{urllib.parse.quote(video_id, safe='')}/content"
    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = out_path + ".part"
    try:
        with OPENER.open(content_url, timeout=600) as resp, open(tmp_path, "wb") as f:
            shutil.copyfileobj(resp, f)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        die(f"下载 {content_url} 失败 HTTP {e.code}: {detail[:800]}")
    except urllib.error.URLError as e:
        die(f"下载 {content_url} 失败：{e.reason}")
    os.replace(tmp_path, out_path)

    size_mb = os.path.getsize(out_path) / 1024 / 1024
    extra = []
    if info.get("inference_time_s") is not None:
        extra.append(f"inference_time={info['inference_time_s']}s")
    if info.get("peak_memory_mb") is not None:
        extra.append(f"peak_memory={info['peak_memory_mb']}MB")
    suffix = ("，" + "，".join(extra)) if extra else ""
    print(f"[完成] 已保存 {out_path}（{size_mb:.1f} MB，总耗时 {int(time.time() - started)}s{suffix}）")


if __name__ == "__main__":
    main()