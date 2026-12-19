"""单进程单卡任务队列。上传素材、临时视频和最终输出在同一文件系统上。"""

import fcntl
import json
import logging
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from queue import Full
from typing import BinaryIO

log = logging.getLogger("h3")
JOB_ID = re.compile(r"[0-9a-f]{32}")


@contextmanager
def reserve_output(output_dir: str):
    """恢复中断任务前先锁定输出目录，避免第二个进程误清理正在运行的任务。"""
    records = Path(output_dir) / ".jobs"
    records.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (records / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"已有服务使用 {output_dir}，请勿重复启动") from exc
        yield


@dataclass
class Task:
    job_id: str
    workdir: Path
    params: dict
    references: list[tuple[str, Path]] = field(default_factory=list)
    started: float | None = None
    stage: str = "preparing"


class JobQueue:
    def __init__(self, output_dir: str, ttl_hours: float, max_jobs: int, generate: Callable):
        if max_jobs < 1:
            raise ValueError("MAX_JOBS 必须大于 0")
        self.output = Path(output_dir)
        self.records = self.output / ".jobs"
        self.ttl = ttl_hours * 3600
        self.generate = generate
        self._slots = threading.BoundedSemaphore(max_jobs)
        self._active: dict[str, Task] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3")
        self._recover()
        self._cleanup()

    def close(self):
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._recover()

    def submit(self, params: dict, uploads: Iterable[tuple[str, str, BinaryIO]]) -> tuple[str, Future]:
        if not self._slots.acquire(blocking=False):
            raise Full
        job_id = uuid.uuid4().hex
        task = Task(job_id, self.records / f"{job_id}.work", params)
        try:
            task.workdir.mkdir(mode=0o700)
            # FastAPI 会在响应后关闭 UploadFile。先拷贝，后台线程只持有本地路径。
            for kind, filename, stream in uploads:
                path = task.workdir / filename
                with path.open("wb") as target:
                    shutil.copyfileobj(stream, target)
                task.references.append((kind, path))
            with self._lock:
                self._active[job_id] = task
                future = self._executor.submit(self._run, task)
            log.info("job %s queued", job_id)
            return job_id, future
        except Exception:
            with self._lock:
                self._active.pop(job_id, None)
            shutil.rmtree(task.workdir, ignore_errors=True)
            self._slots.release()
            raise

    def _run(self, task: Task) -> dict:
        job_id = task.job_id

        def set_stage(stage: str):
            with self._lock:
                task.stage = stage
            log.info("job %s %s", job_id, stage)

        try:
            with self._lock:
                task.started = time.monotonic()
            try:
                self.generate(task, set_stage)
                filename = f"{job_id}.mp4"
                video = task.workdir / filename
                size = video.stat().st_size
                if not size:
                    raise ValueError("编码后的视频为空")
                # 编码成功后才公开文件，下载接口不会读到正在写入的 MP4。
                video.replace(self.output / filename)
                result = {"status": "succeeded", "file": filename, "size_bytes": size}
            except Exception as exc:
                log.exception("ref2va failed (job %s, %s)", job_id, task.stage)
                result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:1000]}
            result["elapsed_s"] = round(time.monotonic() - task.started, 1)
            self._save(task.workdir, result)
            log.info("job %s %s in %.1fs", job_id, result["status"], result["elapsed_s"])
            return result
        finally:
            with self._lock:
                self._active.pop(job_id)
            self._slots.release()
            self._cleanup()

    def status(self, job_id: str) -> dict | None:
        if not JOB_ID.fullmatch(job_id):
            return None
        with self._lock:
            task = self._active.get(job_id)
            if task is not None:
                if task.started is None:
                    queued = [key for key, value in self._active.items() if value.started is None]
                    return {"status": "queued", "queue_position": queued.index(job_id) + 1}
                return {
                    "status": "running",
                    "stage": task.stage,
                    "elapsed_s": round(time.monotonic() - task.started, 1),
                }

        record = self.records / f"{job_id}.json"
        try:
            result = json.loads(record.read_text(encoding="utf-8"))
            if result["status"] == "failed":
                return None if self._expired(record) else result
        except (FileNotFoundError, json.JSONDecodeError):
            # 兼容升级前已生成的 MP4，以及发布后、记录写入前重启的情况。
            result = {"status": "succeeded"}
        try:
            video = self.video_path(f"{job_id}.mp4")
            if video is not None:
                return {**result, "file": video.name, "size_bytes": video.stat().st_size}
            workdir = self.records / f"{job_id}.work"
            if workdir.is_dir() and not self._expired(workdir):
                return {"status": "failed", "error": "保存任务记录失败，请查看服务日志"}
        except FileNotFoundError:
            pass  # 恰好被过期清理
        return None

    def video_path(self, filename: str) -> Path | None:
        if not re.fullmatch(r"[0-9a-f]{32}\.mp4", filename):
            return None
        path = self.output / filename
        try:
            return path if path.is_file() and not self._expired(path) else None
        except FileNotFoundError:
            return None

    def _save(self, workdir: Path, result: dict):
        try:
            tmp = workdir / "result.json"
            tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            tmp.replace(workdir.with_suffix(".json"))
        except OSError:
            # 磁盘写满时仍可凭 MP4 查询成功结果。失败时保留空目录作为中断标记。
            log.exception("保存任务记录失败：%s", workdir.stem)
            for path in workdir.iterdir():
                path.unlink(missing_ok=True)
        else:
            shutil.rmtree(workdir, ignore_errors=True)

    def _recover(self):
        # 仅在队列未启动或已关闭时执行。中断的请求不自动重跑，避免重复占用 GPU。
        for workdir in self.records.glob("*.work"):
            if not JOB_ID.fullmatch(workdir.stem) or not workdir.is_dir():
                continue
            if workdir.with_suffix(".json").exists() or (self.output / f"{workdir.stem}.mp4").exists():
                shutil.rmtree(workdir, ignore_errors=True)
            else:
                self._save(workdir, {"status": "failed", "error": "服务重启导致任务中断，请重新提交"})

    def _expired(self, path: Path) -> bool:
        return self.ttl > 0 and path.stat().st_mtime < time.time() - self.ttl

    def _cleanup(self):
        if self.ttl <= 0:
            return
        for parent, pattern in ((self.output, "*.mp4"), (self.records, "*.json")):
            for path in parent.glob(pattern):
                try:
                    if JOB_ID.fullmatch(path.stem) and self._expired(path):
                        path.unlink()
                except OSError:
                    log.warning("清理过期文件失败：%s", path, exc_info=True)
