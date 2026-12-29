from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.concurrency import OverloadedError, PriorityConcurrencyLimiter
from app.config import load_settings
from app.main import app, health
from app.plugin_loader import ModelPool, PluginHost
from lib.Models import EmbeddingModel, STTModel, TTSModel


class BlockingTTSModel(TTSModel):
    def __init__(self, entered: threading.Event, release: threading.Event):
        super().__init__("blocking-tts")
        self.entered = entered
        self.release = release

    def synthesize(self, text: str, voice: str):
        self.entered.set()
        self.release.wait(timeout=5.0)
        yield b"\x00\x00" * 1200


class BlockingSTTModel(STTModel):
    def __init__(self, entered: threading.Event, release: threading.Event):
        super().__init__("blocking-stt")
        self.entered = entered
        self.release = release

    def transcribe(self, audio):
        self.entered.set()
        self.release.wait(timeout=5.0)
        return "ok"


class SimpleEmbeddingModel(EmbeddingModel):
    def __init__(self):
        super().__init__("simple-emb")

    def create_embedding(self, input_text: str):
        return self.model_name, [1.0, 2.0]


class ConcurrencyFakeHost:
    def __init__(
        self,
        *,
        stt_models: list[STTModel],
        tts_models: list[TTSModel],
        embedding_models: list[EmbeddingModel],
        max_concurrent_requests: int | None,
    ):
        self.plugins: list[object] = []
        self.failed_plugins: list[object] = []
        self.stt_model = stt_models[0] if stt_models else None
        self.tts_model = tts_models[0] if tts_models else None
        self.embedding_model = embedding_models[0] if embedding_models else None
        self.model_pools = {
            "stt": ModelPool(stt_models) if stt_models else None,
            "tts": ModelPool(tts_models) if tts_models else None,
            "embedding": ModelPool(embedding_models) if embedding_models else None,
        }
        self.request_limiter = (
            PriorityConcurrencyLimiter(max_concurrent_requests)
            if max_concurrent_requests is not None
            else None
        )

    def model_list(self) -> list[object]:
        return []


class PriorityConcurrencyTests(unittest.TestCase):
    def test_fail_fast_rejects_immediately_when_full(self) -> None:
        limiter = PriorityConcurrencyLimiter(1)
        limiter.acquire(priority="realtime", fail_fast=True)
        self.assertEqual(limiter.active, 1)

        with self.assertRaises(OverloadedError):
            limiter.acquire(priority="realtime", fail_fast=True)

        self.assertEqual(limiter.active, 1)
        limiter.release()
        self.assertEqual(limiter.active, 0)

    def test_realtime_jumps_ahead_of_queued_background_waiters(self) -> None:
        limiter = PriorityConcurrencyLimiter(1)
        limiter.acquire(priority="realtime")

        order: list[str] = []
        bg1_ready = threading.Event()
        bg2_ready = threading.Event()
        rt_ready = threading.Event()

        def worker(name: str, priority: str, ready: threading.Event) -> None:
            ready.set()
            with limiter.lease(priority=priority):  # type: ignore[arg-type]
                order.append(name)

        t_bg1 = threading.Thread(target=worker, args=("bg1", "background", bg1_ready))
        t_bg2 = threading.Thread(target=worker, args=("bg2", "background", bg2_ready))
        t_rt = threading.Thread(target=worker, args=("rt1", "realtime", rt_ready))

        t_bg1.start()
        bg1_ready.wait(timeout=2)
        time.sleep(0.02)
        t_bg2.start()
        bg2_ready.wait(timeout=2)
        time.sleep(0.02)
        t_rt.start()
        rt_ready.wait(timeout=2)
        time.sleep(0.02)

        limiter.release()
        for t in (t_bg1, t_bg2, t_rt):
            t.join(timeout=3)

        self.assertEqual(order, ["rt1", "bg1", "bg2"])
        self.assertEqual(limiter.active, 0)

    def test_model_pool_fail_fast_and_priority(self) -> None:
        m = SimpleEmbeddingModel()
        pool = ModelPool([m])
        first = pool.acquire(fail_fast=True)
        self.assertIs(first, m)

        with self.assertRaises(OverloadedError):
            pool.acquire(fail_fast=True)

        order: list[str] = []

        def grab(label: str, priority: str) -> None:
            with pool.lease(priority=priority):  # type: ignore[arg-type]
                order.append(label)

        t_bg = threading.Thread(target=grab, args=("bg", "background"))
        t_rt = threading.Thread(target=grab, args=("rt", "realtime"))
        t_bg.start()
        time.sleep(0.02)
        t_rt.start()
        time.sleep(0.02)

        pool.release(first)
        t_bg.join(timeout=3)
        t_rt.join(timeout=3)
        self.assertEqual(order, ["rt", "bg"])

    def test_config_and_plugin_host_validate_max_concurrent_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sf = Path(tmp) / "settings.json"
            sf.write_text(json.dumps({"max_concurrent_requests": 6}), encoding="utf-8")
            with patch.dict(os.environ, {"COVAS_SETTINGS_FILE": str(sf)}, clear=False):
                loaded = load_settings()
            self.assertEqual(loaded["max_concurrent_requests"], 6)

            with patch.dict(
                os.environ,
                {"COVAS_SETTINGS_FILE": str(sf), "COVAS_MAX_CONCURRENT_REQUESTS": "8"},
                clear=False,
            ):
                loaded_env = load_settings()
            self.assertEqual(loaded_env["max_concurrent_requests"], 8)

            host = PluginHost(tmp, {"max_concurrent_requests": 6})
            self.assertIsNotNone(host.request_limiter)
            assert host.request_limiter is not None
            self.assertEqual(host.request_limiter.limit, 6)

            for bad in (0, -1, True, "6", 999):
                with self.assertRaises(ValueError):
                    PluginHost(tmp, {"max_concurrent_requests": bad})

    def test_http_endpoints_share_host_limit_fail_fast_and_queue_fallback(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        tts1 = BlockingTTSModel(entered, release)
        tts2 = BlockingTTSModel(threading.Event(), threading.Event())
        tts2.release.set()
        stt1 = BlockingSTTModel(threading.Event(), threading.Event())
        stt1.release.set()
        emb1 = SimpleEmbeddingModel()

        fake_host = ConcurrencyFakeHost(
            stt_models=[stt1],
            tts_models=[tts1, tts2],
            embedding_models=[emb1],
            max_concurrent_requests=1,
        )
        fake_settings = {
            "max_concurrent_requests": 1,
            "tts": {"provider": "blocking-tts"},
            "stt": {"provider": "blocking-stt"},
            "embedding": {"provider": "simple-emb"},
        }

        with (
            patch("app.main.host", fake_host),
            patch("app.main.settings", fake_settings),
            patch("app.main.decode_upload_to_audio_data", return_value=object()),
        ):
            app.state.settings = {}
            client = TestClient(app)

            first_result: dict[str, int] = {}

            def run_first_tts() -> None:
                resp = client.post(
                    "/v1/audio/speech",
                    headers={"X-Priority": "realtime", "X-Fail-Fast": "true"},
                    json={"model": "blocking-tts", "voice": "default", "input": "Hold slot", "response_format": "pcm"},
                )
                first_result["status"] = resp.status_code

            t1 = threading.Thread(target=run_first_tts)
            t1.start()
            self.assertTrue(entered.wait(timeout=3.0))

            # Health reports active_requests=1 / max_concurrent_requests=1
            h = health()
            self.assertEqual(h["max_concurrent_requests"], 1)
            self.assertEqual(h["active_requests"], 1)

            # Fail-fast rejects TTS, STT, and Embeddings immediately with 503 + Retry-After
            r_tts = client.post(
                "/v1/audio/speech",
                headers={"X-Priority": "realtime", "X-Fail-Fast": "true"},
                json={"model": "blocking-tts", "voice": "default", "input": "Busy", "response_format": "pcm"},
            )
            self.assertEqual(r_tts.status_code, 503)
            self.assertEqual(r_tts.headers.get("retry-after"), "1")

            r_stt = client.post(
                "/v1/audio/transcriptions",
                headers={"X-Priority": "realtime", "X-Fail-Fast": "true"},
                data={"model": "blocking-stt"},
                files={"file": ("speech.wav", b"audio", "audio/wav")},
            )
            self.assertEqual(r_stt.status_code, 503)

            r_emb = client.post(
                "/v1/embeddings",
                headers={"X-Priority": "realtime", "X-Fail-Fast": "true"},
                json={"model": "simple-emb", "input": "hello"},
            )
            self.assertEqual(r_emb.status_code, 503)

            # Queued fallback (X-Fail-Fast: false) waits cleanly until the active stream releases
            queued_result: dict[str, int] = {}

            def run_queued_emb() -> None:
                resp = client.post(
                    "/v1/embeddings",
                    headers={"X-Priority": "realtime", "X-Fail-Fast": "false"},
                    json={"model": "simple-emb", "input": "queued"},
                )
                queued_result["status"] = resp.status_code

            t2 = threading.Thread(target=run_queued_emb)
            t2.start()
            time.sleep(0.05)
            release.set()

            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            self.assertEqual(first_result.get("status"), 200)
            self.assertEqual(queued_result.get("status"), 200)
            assert fake_host.request_limiter is not None
            self.assertEqual(fake_host.request_limiter.active, 0)

    def test_modality_pool_fail_fast_releases_host_slot(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        stt1 = BlockingSTTModel(entered, release)
        fake_host = ConcurrencyFakeHost(
            stt_models=[stt1],
            tts_models=[],
            embedding_models=[],
            max_concurrent_requests=6,
        )
        fake_settings = {"max_concurrent_requests": 6, "stt": {"provider": "blocking-stt"}}

        with (
            patch("app.main.host", fake_host),
            patch("app.main.settings", fake_settings),
            patch("app.main.decode_upload_to_audio_data", return_value=object()),
        ):
            app.state.settings = {}
            client = TestClient(app)

            def run_stt() -> None:
                client.post(
                    "/v1/audio/transcriptions",
                    data={"model": "blocking-stt"},
                    files={"file": ("speech.wav", b"audio", "audio/wav")},
                )

            t = threading.Thread(target=run_stt)
            t.start()
            self.assertTrue(entered.wait(timeout=3.0))

            # 2nd STT fails fast on modality pool exhaustion (1/1) without leaking the host slot (should remain 1/6)
            r2 = client.post(
                "/v1/audio/transcriptions",
                headers={"X-Priority": "realtime", "X-Fail-Fast": "true"},
                data={"model": "blocking-stt"},
                files={"file": ("speech.wav", b"audio", "audio/wav")},
            )
            self.assertEqual(r2.status_code, 503)
            assert fake_host.request_limiter is not None
            self.assertEqual(fake_host.request_limiter.active, 1)

            release.set()
            t.join(timeout=3.0)
            self.assertEqual(fake_host.request_limiter.active, 0)

    def test_async_limiter_and_pool_cancel_without_slot_leak(self) -> None:
        import asyncio

        async def scenario() -> None:
            limiter = PriorityConcurrencyLimiter(1)
            await limiter.acquire_async(priority="realtime")
            self.assertEqual(limiter.active, 1)

            cancelled_task = asyncio.create_task(limiter.acquire_async(priority="realtime"))
            live_task = asyncio.create_task(limiter.acquire_async(priority="background"))
            await asyncio.sleep(0.01)
            self.assertEqual(limiter.waiting, 2)

            cancelled_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await cancelled_task
            self.assertEqual(limiter.waiting, 1)

            limiter.release()
            await asyncio.wait_for(live_task, timeout=1.0)
            self.assertEqual(limiter.active, 1)
            self.assertEqual(limiter.waiting, 0)
            limiter.release()
            self.assertEqual(limiter.active, 0)

            # Same for ModelPool.acquire_async
            m = SimpleEmbeddingModel()
            pool = ModelPool([m])
            first = await pool.acquire_async()
            self.assertIs(first, m)

            p_cancel = asyncio.create_task(pool.acquire_async(priority="realtime"))
            p_live = asyncio.create_task(pool.acquire_async(priority="background"))
            await asyncio.sleep(0.01)
            p_cancel.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await p_cancel

            pool.release(first)
            got = await asyncio.wait_for(p_live, timeout=1.0)
            self.assertIs(got, m)
            pool.release(got)

        asyncio.run(scenario())

    def test_queued_http_request_cancels_on_client_disconnect_without_running_inference(self) -> None:
        import asyncio

        call_count = 0

        class CountingEmbeddingModel(EmbeddingModel):
            def __init__(self):
                super().__init__("counting-emb")

            def create_embedding(self, input_text: str):
                nonlocal call_count
                call_count += 1
                return self.model_name, [1.0, 2.0]

        entered = threading.Event()
        release = threading.Event()
        tts1 = BlockingTTSModel(entered, release)
        emb = CountingEmbeddingModel()
        fake_host = ConcurrencyFakeHost(
            stt_models=[],
            tts_models=[tts1],
            embedding_models=[emb],
            max_concurrent_requests=1,
        )
        fake_settings = {
            "max_concurrent_requests": 1,
            "tts": {"provider": "blocking-tts", "voice": "default", "response_format": "pcm"},
            "embedding": {"provider": "counting-emb"},
        }

        async def run_asgi_disconnect() -> list[dict[str, object]]:
            body = json.dumps({"model": "counting-emb", "input": "should-never-run"}).encode("utf-8")
            disconnect_ev = asyncio.Event()
            sent_body = False
            sent_messages: list[dict[str, object]] = []

            async def receive() -> dict[str, object]:
                nonlocal sent_body
                if not sent_body:
                    sent_body = True
                    return {"type": "http.request", "body": body, "more_body": False}
                if disconnect_ev.is_set():
                    return {"type": "http.disconnect"}
                await disconnect_ev.wait()
                return {"type": "http.disconnect"}

            async def send(msg: dict[str, object]) -> None:
                sent_messages.append(msg)

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/v1/embeddings",
                "raw_path": b"/v1/embeddings",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"x-priority", b"realtime"),
                    (b"x-fail-fast", b"false"),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 8000),
            }

            req_task = asyncio.create_task(app(scope, receive, send))
            # Wait until request is visibly queued behind the active TTS slot
            deadline = time.monotonic() + 2.0
            assert fake_host.request_limiter is not None
            while fake_host.request_limiter.waiting < 1 and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            self.assertEqual(fake_host.request_limiter.waiting, 1)

            # Simulate client/Worker timeout disconnecting while queued
            disconnect_ev.set()
            await asyncio.wait_for(req_task, timeout=2.0)
            self.assertEqual(fake_host.request_limiter.waiting, 0)
            return sent_messages

        with (
            patch("app.main.host", fake_host),
            patch("app.main.settings", fake_settings),
        ):
            app.state.settings = {}
            client = TestClient(app)

            def run_blocking_tts() -> None:
                client.post(
                    "/v1/audio/speech",
                    json={"model": "blocking-tts", "input": "hold slot", "voice": "default", "response_format": "pcm"},
                )

            t1 = threading.Thread(target=run_blocking_tts)
            t1.start()
            self.assertTrue(entered.wait(timeout=3.0))

            try:
                msgs = asyncio.run(run_asgi_disconnect())
                start_msg = next(m for m in msgs if m.get("type") == "http.response.start")
                self.assertEqual(start_msg["status"], 499)
            finally:
                release.set()
                t1.join(timeout=3.0)

            assert fake_host.request_limiter is not None
            self.assertEqual(fake_host.request_limiter.active, 0)
            self.assertEqual(call_count, 0)


if __name__ == "__main__":
    unittest.main()
