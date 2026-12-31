from __future__ import annotations

import json
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import jwt
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.audio import wav_stream_header
from app.main import app
from app.plugin_loader import PluginHost
from app.stt_streaming import PCMStreamNormalizer


SECRET = "0123456789abcdef0123456789abcdef"


def _make_token() -> str:
    return jwt.encode(
        {"sub": str(uuid4()), "iat": int(time.time()), "rpm": 120},
        SECRET,
        algorithm="HS256",
    )


def _make_wav(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    pcm = b"\x01\x00" * int(sample_rate * duration_sec)
    return wav_stream_header(
        sample_rate=sample_rate,
        channels=1,
        sample_width=2,
        data_size=len(pcm),
    ) + pcm


def _write_stt_test_plugins(root: Path) -> None:
    # 1. Native StreamingSTTModel plugin (only implements create_stream, plus thread-affinity check)
    streaming_dir = root / "cn-plugin-stream-stt"
    streaming_dir.mkdir()
    (streaming_dir / "__init__.py").write_text("", encoding="utf-8")
    (streaming_dir / "manifest.json").write_text(
        json.dumps(
            {
                "guid": "stream-stt-guid",
                "name": "Stream STT Plugin",
                "version": "1.0.0",
                "entrypoint": "cn-plugin-stream-stt.py",
            }
        ),
        encoding="utf-8",
    )
    (streaming_dir / "cn-plugin-stream-stt.py").write_text(
        textwrap.dedent(
            """
            import threading
            from lib.Models import STTAudioStream, StreamingSTTModel
            from lib.PluginBase import PluginBase
            from lib.PluginSettingDefinitions import ModelProviderDefinition

            class RecordingStream(STTAudioStream):
                def __init__(self, model, language=None):
                    self.model = model
                    self.language = language
                    self.thread_ids = {threading.get_ident()}
                    self.chunks = []
                    self.finished = False
                    self.closed = False

                def accept_audio(self, pcm: bytes) -> None:
                    self.thread_ids.add(threading.get_ident())
                    assert len(pcm) % 2 == 0, f"Unaligned PCM chunk: {len(pcm)}"
                    self.chunks.append(bytes(pcm))

                def finish(self) -> str:
                    self.thread_ids.add(threading.get_ident())
                    self.finished = True
                    total_bytes = sum(len(c) for c in self.chunks)
                    lang = self.language or "auto"
                    return f"stream:{lang}:chunks={len(self.chunks)}:bytes={total_bytes}"

                def close(self) -> None:
                    self.thread_ids.add(threading.get_ident())
                    self.closed = True

            class NativeStreamSTT(StreamingSTTModel):
                def __init__(self):
                    super().__init__("stream-stt")
                    self.streams = []

                def create_stream(self, *, language=None):
                    s = RecordingStream(self, language=language)
                    self.streams.append(s)
                    return s

            class StreamSTTPlugin(PluginBase):
                def __init__(self, manifest):
                    super().__init__(manifest)
                    self.model_providers = [
                        ModelProviderDefinition(
                            kind="stt",
                            id="stream-stt",
                            label="Stream STT",
                            settings_config=[],
                        )
                    ]

                def create_model(self, provider_id, settings):
                    if provider_id == "stream-stt":
                        return NativeStreamSTT()
                    raise ValueError(provider_id)
            """
        ),
        encoding="utf-8",
    )

    # 2. Classic non-streaming STTModel plugin
    batch_dir = root / "cn-plugin-batch-stt"
    batch_dir.mkdir()
    (batch_dir / "__init__.py").write_text("", encoding="utf-8")
    (batch_dir / "manifest.json").write_text(
        json.dumps(
            {
                "guid": "batch-stt-guid",
                "name": "Batch STT Plugin",
                "version": "1.0.0",
                "entrypoint": "plugin.py",
            }
        ),
        encoding="utf-8",
    )
    (batch_dir / "plugin.py").write_text(
        textwrap.dedent(
            """
            from lib.Models import STTModel
            from lib.PluginBase import PluginBase
            from lib.PluginSettingDefinitions import ModelProviderDefinition

            class BatchSTT(STTModel):
                def __init__(self):
                    super().__init__("batch-stt")
                    self.calls = []

                def transcribe(self, audio, *, language=None, prompt=None):
                    raw = audio.get_raw_data(convert_rate=16000, convert_width=2)
                    self.calls.append((len(raw), language, prompt))
                    return f"batch:{language or 'auto'}:{prompt or '-'}:bytes={len(raw)}"

            class BatchSTTPlugin(PluginBase):
                def __init__(self, manifest):
                    super().__init__(manifest)
                    self.model_providers = [
                        ModelProviderDefinition(
                            kind="stt",
                            id="batch-stt",
                            label="Batch STT",
                            settings_config=[],
                        )
                    ]

                def create_model(self, provider_id, settings):
                    if provider_id == "batch-stt":
                        return BatchSTT()
                    raise ValueError(provider_id)
            """
        ),
        encoding="utf-8",
    )


class PCMStreamNormalizerTests(unittest.TestCase):
    def test_aligns_misaligned_mono_pcm16_chunks(self) -> None:
        norm = PCMStreamNormalizer(sample_rate=16000, channels=1, sample_width=2)
        out1 = norm.push(b"\x01\x00\x02")
        out2 = norm.push(b"\x00\x03\x00")
        self.assertEqual(out1, b"\x01\x00")
        self.assertEqual(out2, b"\x02\x00\x03\x00")
        self.assertEqual(norm.total_input_bytes, 6)

    def test_downmixes_stereo_and_resamples_to_16khz_mono(self) -> None:
        norm = PCMStreamNormalizer(sample_rate=32000, channels=2, sample_width=2)
        # 3200 stereo frames at 32 kHz (0.1 s) -> 1600 mono frames at 16 kHz = 3200 bytes
        stereo_frame = b"\xe8\x03\xe8\x03"  # L=1000, R=1000
        out = norm.push(stereo_frame * 3200)
        self.assertEqual(len(out), 3200)
        self.assertAlmostEqual(norm.duration_sec, 0.1, places=3)


class StreamingSTTApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _write_stt_test_plugins(Path(self._tmp.name))

        self.host_settings = {
            "max_concurrent_requests": 2,
            "max_stt_audio_sec": 2.0,
            "auth": {"jwt_secret": SECRET, "jwt_algorithms": ["HS256"]},
            "defaults": {"stt": "stream-stt/stream-stt"},
            "plugins": {
                "stream-stt": {"guid": "stream-stt-guid", "concurrency": 1},
                "batch-stt": {"guid": "batch-stt-guid", "concurrency": 1},
            },
        }
        self.plugin_host = PluginHost(self._tmp.name, self.host_settings).load()
        self.assertEqual(self.plugin_host.failed_plugins, [])
        self.auth_headers = {"Authorization": f"Bearer {_make_token()}"}

    def test_catalog_and_health_advertise_streaming_capabilities(self) -> None:
        with patch("app.main.host", self.plugin_host), patch("app.main.settings", self.host_settings):
            app.state.settings = self.host_settings
            client = TestClient(app)

            cat = client.get("/api/v1/catalog", headers=self.auth_headers).json()
            by_id = {p["id"]: p for p in cat["providers"]}

            stream_entry = by_id["stream-stt/stream-stt"]
            self.assertTrue(stream_entry["streaming"])
            self.assertTrue(stream_entry["native_streaming"])
            self.assertEqual(stream_entry["endpoints"]["stream"], "/api/v1/stt/stream-stt/stream")
            self.assertEqual(
                stream_entry["endpoints"]["stream_qualified"],
                "/api/v1/stt/stream-stt/stream-stt/stream",
            )
            self.assertEqual(stream_entry["audio"]["sample_rate"], 16000)

            batch_entry = by_id["batch-stt/batch-stt"]
            self.assertTrue(batch_entry["streaming"])
            self.assertFalse(batch_entry["native_streaming"])
            self.assertEqual(batch_entry["endpoints"]["stream"], "/api/v1/stt/batch-stt/stream")

            health = client.get("/health").json()
            self.assertTrue(health["loaded_providers"]["stream-stt/stream-stt"]["native_streaming"])
            self.assertFalse(health["loaded_providers"]["batch-stt/batch-stt"]["native_streaming"])

    def test_non_streaming_endpoints_work_with_streaming_model(self) -> None:
        wav_data = _make_wav(duration_sec=0.25)
        with patch("app.main.host", self.plugin_host), patch("app.main.settings", self.host_settings):
            app.state.settings = self.host_settings
            client = TestClient(app)

            # Custom non-streaming endpoint driving StreamingSTTModel
            resp = client.post(
                "/api/v1/stt/stream-stt",
                headers=self.auth_headers,
                data={"language": "de"},
                files={"file": ("speech.wav", wav_data, "audio/wav")},
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            payload = resp.json()
            self.assertEqual(payload["provider"], "stream-stt/stream-stt")
            self.assertTrue(payload["text"].startswith("stream:de:"))
            self.assertIn("bytes=8000", payload["text"])

            # OpenAI-compatible non-streaming endpoint driving default StreamingSTTModel
            openai_resp = client.post(
                "/v1/audio/transcriptions",
                headers=self.auth_headers,
                data={"language": "en"},
                files={"file": ("speech.wav", wav_data, "audio/wav")},
            )
            self.assertEqual(openai_resp.status_code, 200, openai_resp.text)
            self.assertIn("stream:en:", openai_resp.json()["text"])

    def test_http_streaming_with_native_and_non_streaming_models(self) -> None:
        pcm_chunks = [b"\x01\x00" * 800 + b"\x02", b"\x00" + b"\x03\x00" * 799]  # 3200 bytes total, misaligned split

        def chunk_iter():
            for chunk in pcm_chunks:
                yield chunk

        with patch("app.main.host", self.plugin_host), patch("app.main.settings", self.host_settings):
            app.state.settings = self.host_settings
            client = TestClient(app)

            # 1. Native StreamingSTTModel over HTTP chunked streaming
            native_resp = client.post(
                "/api/v1/stt/stream-stt/stream?language=fr",
                headers={**self.auth_headers, "Content-Type": "audio/pcm"},
                content=chunk_iter(),
            )
            self.assertEqual(native_resp.status_code, 200, native_resp.text)
            self.assertEqual(native_resp.headers["x-stt-streaming"], "native")
            self.assertEqual(native_resp.headers["x-provider-id"], "stream-stt/stream-stt")
            native_json = native_resp.json()
            self.assertEqual(native_json["mode"], "native")
            self.assertTrue(native_json["streaming"])
            self.assertEqual(native_json["audio_duration_sec"], 0.1)
            self.assertIn("stream:fr:", native_json["text"])
            self.assertIn("bytes=3200", native_json["text"])

            # Verify single-thread affinity on native stream
            stream_model = self.plugin_host.get_provider("stt", "stream-stt", "stream-stt").primary_model
            self.assertEqual(len(stream_model.streams[-1].thread_ids), 1)
            self.assertTrue(stream_model.streams[-1].finished)
            self.assertTrue(stream_model.streams[-1].closed)

            # 2. Classic non-streaming STTModel over HTTP streaming (buffered compatibility layer)
            buffered_resp = client.post(
                "/api/v1/stt/batch-stt/batch-stt/stream?language=es&prompt=Elite",
                headers={**self.auth_headers, "Content-Type": "audio/pcm"},
                content=chunk_iter(),
            )
            self.assertEqual(buffered_resp.status_code, 200, buffered_resp.text)
            self.assertEqual(buffered_resp.headers["x-stt-streaming"], "buffered")
            buffered_json = buffered_resp.json()
            self.assertEqual(buffered_json["mode"], "buffered")
            self.assertEqual(buffered_json["text"], "batch:es:Elite:bytes=3200")
            self.assertEqual(buffered_json["audio_duration_sec"], 0.1)

            # 3. Default OpenAI-style streaming endpoint (/v1/audio/transcriptions/stream)
            default_resp = client.post(
                "/v1/audio/transcriptions/stream",
                headers={**self.auth_headers, "Content-Type": "audio/pcm"},
                content=chunk_iter(),
            )
            self.assertEqual(default_resp.status_code, 200, default_resp.text)
            self.assertEqual(default_resp.json()["provider"], "stream-stt/stream-stt")

    def test_http_streaming_enforces_auth_options_and_duration_limit(self) -> None:
        with patch("app.main.host", self.plugin_host), patch("app.main.settings", self.host_settings):
            app.state.settings = self.host_settings
            client = TestClient(app)

            # Auth required
            unauth = client.post("/api/v1/stt/stream-stt/stream", content=b"\x00\x00" * 100)
            self.assertEqual(unauth.status_code, 401)

            # Unsupported option rejected up front with 422
            bad_opt = client.post(
                '/api/v1/stt/stream-stt/stream?settings={"unknown_knob":1}',
                headers=self.auth_headers,
                content=b"\x00\x00" * 100,
            )
            self.assertEqual(bad_opt.status_code, 422)

            # Duration > max_stt_audio_sec (2.0s = 64000 bytes) rejected with 413
            oversized = client.post(
                "/api/v1/stt/stream-stt/stream",
                headers=self.auth_headers,
                content=b"\x00\x00" * 40000,  # 2.5s
            )
            self.assertEqual(oversized.status_code, 413)
            self.assertEqual(self.plugin_host.request_limiter.active, 0)

    def test_websocket_streaming_with_native_and_buffered_models(self) -> None:
        with patch("app.main.host", self.plugin_host), patch("app.main.settings", self.host_settings):
            app.state.settings = self.host_settings
            client = TestClient(app)

            # 1. Unauthenticated WebSocket rejected before upgrade
            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect("/api/v1/stt/stream-stt/stream"):
                    pass

            # 2. Native StreamingSTTModel over WebSocket (Bearer header)
            with client.websocket_connect(
                "/api/v1/stt/stream-stt/stream?language=de",
                headers=self.auth_headers,
            ) as ws:
                ready = ws.receive_json()
                self.assertEqual(ready["type"], "ready")
                self.assertEqual(ready["mode"], "native")
                self.assertEqual(ready["provider"], "stream-stt/stream-stt")

                # Misaligned binary chunks
                ws.send_bytes(b"\x01\x00" * 400 + b"\x02")
                ws.send_bytes(b"\x00" + b"\x03\x00" * 399)
                ws.send_json({"type": "finish"})

                result = ws.receive_json()
                self.assertEqual(result["type"], "result")
                self.assertEqual(result["mode"], "native")
                self.assertEqual(result["audio_duration_sec"], 0.05)
                self.assertIn("stream:de:", result["text"])
                self.assertIn("bytes=1600", result["text"])

            # 3. Non-streaming STTModel over WebSocket (query token fallback)
            token = _make_token()
            with client.websocket_connect(
                f"/api/v1/stt/batch-stt/stream?token={token}&language=en&prompt=Docking"
            ) as ws:
                ready = ws.receive_json()
                self.assertEqual(ready["type"], "ready")
                self.assertEqual(ready["mode"], "buffered")

                ws.send_bytes(b"\x00\x00" * 800)
                ws.send_bytes(b"\x00\x00" * 800)
                ws.send_json({"type": "finish"})

                result = ws.receive_json()
                self.assertEqual(result["type"], "result")
                self.assertEqual(result["mode"], "buffered")
                self.assertEqual(result["text"], "batch:en:Docking:bytes=3200")

            # 4. WebSocket cancel releases slot without finishing
            stream_model = self.plugin_host.get_provider("stt", "stream-stt", "stream-stt").primary_model
            before_count = len(stream_model.streams)
            with client.websocket_connect(
                "/v1/audio/transcriptions/stream",
                headers=self.auth_headers,
            ) as ws:
                ready = ws.receive_json()
                self.assertEqual(ready["type"], "ready")
                ws.send_bytes(b"\x00\x00" * 400)
                ws.send_json({"type": "cancel"})

            self.assertEqual(len(stream_model.streams), before_count + 1)
            self.assertFalse(stream_model.streams[-1].finished)
            self.assertTrue(stream_model.streams[-1].closed)
            self.assertEqual(self.plugin_host.request_limiter.active, 0)

            # 5. WebSocket duration limit returns 413 error frame and releases slot
            with client.websocket_connect(
                "/api/v1/stt/stream-stt/stream",
                headers=self.auth_headers,
            ) as ws:
                ws.receive_json()  # ready
                ws.send_bytes(b"\x00\x00" * 40000)  # 2.5s > 2.0s max
                err = ws.receive_json()
                self.assertEqual(err["type"], "error")
                self.assertEqual(err["status_code"], 413)

            self.assertEqual(self.plugin_host.request_limiter.active, 0)


if __name__ == "__main__":
    unittest.main()
