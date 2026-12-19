"""不加载模型，在真实的 FastAPI 生命周期内测试任务提交、排队和下载。"""

import os
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import server


def submit(client, image=b"portrait", path="/v1/jobs"):
    return client.post(
        path,
        data={"prompt": "<Picture 1> 微笑", "height": "1280", "width": "736"},
        files={"images": ("portrait.png", image, "image/png")},
    )


def generate(pipe, task, set_stage):
    set_stage("encoding")
    # 读取请求结束后留存的素材，便于核对任务和结果没有串号。
    (task.workdir / f"{task.job_id}.mp4").write_bytes((task.workdir / "img_0.png").read_bytes())


class JobTests(unittest.TestCase):
    def setUp(self):
        outputs = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(
            patch.multiple(
                server,
                OUTPUT_DIR=outputs,
                MAX_JOBS=2,
                OUTPUT_TTL_HOURS=168,
                PUBLIC_BASE_URL="",
                _build_pipe=object,
                _generate=generate,
            )
        )

    def wait_for(self, client, job, expected):
        deadline = time.monotonic() + 5
        while True:
            response = client.get(job["status_url"])
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()
            self.assertEqual(data["job_id"], job["job_id"])
            self.assertEqual(data["status_url"], job["status_url"])
            if data["status"] == expected:
                return data
            if data["status"] in ("failed", "succeeded") or time.monotonic() >= deadline:
                self.fail(f"Expected {expected}, got {data}")
            time.sleep(0.01)

    def test_submit_returns_before_generation_and_queue_is_serial(self):
        started, release = Event(), Event()

        def delayed(pipe, task, set_stage):
            set_stage("generating")
            started.set()
            if not release.wait(5):
                raise TimeoutError("POST did not return before generation finished")
            generate(pipe, task, set_stage)

        with patch.object(server, "_generate", delayed), TestClient(server.app) as client:
            try:
                response = submit(client)
                self.assertEqual(response.status_code, 202)
                first = response.json()
                self.assertEqual(first["status"], "queued")
                self.assertRegex(first["job_id"], r"^[0-9a-f]{32}$")
                self.assertEqual(first["status_url"], f"http://testserver/v1/jobs/{first['job_id']}")
                self.assertEqual(response.headers["location"], first["status_url"])
                self.assertTrue(started.wait(5))
                running = self.wait_for(client, first, "running")
                self.assertEqual(running["stage"], "generating")
                self.assertGreaterEqual(running["elapsed_s"], 0)
                self.assertFalse(running.get("url"))
                second = submit(client, b"second").json()
                self.assertNotEqual(first["job_id"], second["job_id"])
                self.assertEqual(self.wait_for(client, second, "queued")["queue_position"], 1)
                self.assertEqual(submit(client).status_code, 429)
            finally:
                release.set()

            for job, image in ((first, b"portrait"), (second, b"second")):
                done = self.wait_for(client, job, "succeeded")
                self.assertEqual(done["file"], f"{job['job_id']}.mp4")
                self.assertEqual(done["size_bytes"], len(image))
                self.assertGreaterEqual(done["elapsed_s"], 0)
                self.assertEqual(client.get(done["url"]).content, image)

    def test_failure_does_not_publish_partial_file_or_block_next_job(self):
        def fail_once(pipe, task, set_stage):
            generate(pipe, task, set_stage)
            if (task.workdir / "img_0.png").read_bytes() == b"bad":
                raise ValueError("encoding failed")

        with patch.object(server, "_generate", fail_once), TestClient(server.app) as client:
            bad = submit(client, b"bad").json()
            failure = self.wait_for(client, bad, "failed")
            self.assertTrue(failure["error"])
            self.assertFalse(failure.get("url"))
            self.assertEqual(client.get(f"/v1/files/{bad['job_id']}.mp4").status_code, 404)
            good = submit(client).json()
            self.wait_for(client, good, "succeeded")

        with TestClient(server.app) as client:
            self.assertTrue(self.wait_for(client, bad, "failed")["error"])
            done = self.wait_for(client, good, "succeeded")
            self.assertEqual(client.get(done["url"]).content, b"portrait")

    def test_original_endpoint_still_returns_download_url(self):
        with TestClient(server.app) as client:
            response = submit(client, path="/v1/ref2va")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(set(data), {"job_id", "file", "url", "size_bytes", "elapsed_s"})
            self.assertEqual(client.get(data["url"]).content, b"portrait")

    def test_restart_recovers_interrupted_work_and_legacy_video(self):
        root = Path(server.OUTPUT_DIR)
        old, interrupted = "a" * 32, "b" * 32
        (root / f"{old}.mp4").write_bytes(b"old video")
        pending = root / ".jobs" / f"{interrupted}.work"
        pending.mkdir(parents=True)
        (pending / f"{interrupted}.mp4").write_bytes(b"partial")
        with TestClient(server.app) as client:
            with self.assertRaises(RuntimeError), server.reserve_output(server.OUTPUT_DIR):
                self.fail("a second worker obtained the same output directory")
            failure = client.get(f"/v1/jobs/{interrupted}").json()
            self.assertEqual(failure["status"], "failed")
            self.assertFalse(pending.exists())
            self.assertEqual(client.get(f"/v1/files/{interrupted}.mp4").status_code, 404)
            legacy = client.get(f"/v1/jobs/{old}").json()
            self.assertEqual(legacy["status"], "succeeded")
            self.assertNotIn("elapsed_s", legacy)
            self.assertEqual(client.get(legacy["url"]).content, b"old video")

    def test_links_expiry_and_cleanup(self):
        base = "https://video.example.org"
        with patch.object(server, "PUBLIC_BASE_URL", base), TestClient(server.app) as client:
            job = submit(client).json()
            self.assertEqual(job["status_url"], f"{base}/v1/jobs/{job['job_id']}")
            done = self.wait_for(client, job, "succeeded")
            self.assertEqual(done["url"], f"{base}/v1/files/{done['file']}")
            root = Path(server.OUTPUT_DIR)
            video, record = root / done["file"], root / ".jobs" / (job["job_id"] + ".json")
            self.assertFalse(list((root / ".jobs").glob("*.work")))
            for path in (video, record):
                os.utime(path, (1, 1))
            self.assertEqual(client.get(job["status_url"]).status_code, 404)
            self.assertEqual(client.get(done["url"]).status_code, 404)
        with TestClient(server.app):
            self.assertFalse(video.exists())
            self.assertFalse(record.exists())

    def test_invalid_requests(self):
        with TestClient(server.app) as client:
            self.assertEqual(client.post("/v1/jobs", data={"prompt": "hello"}).status_code, 400)
            self.assertEqual(client.post("/v1/jobs").status_code, 422)
            for job_id in ("invalid", "0" * 32):
                self.assertEqual(client.get(f"/v1/jobs/{job_id}").status_code, 404)
