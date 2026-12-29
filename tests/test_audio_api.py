from __future__ import annotations

import unittest
import threading
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.concurrency import PriorityConcurrencyLimiter
from app.main import app
from app.plugin_loader import ModelPool
from lib.Models import STTModel, TTSModel


def _fake_audio_data(duration_sec: float, sample_rate: int = 16000, sample_width: int = 2) -> SimpleNamespace:
    num_bytes = int(round(duration_sec * sample_rate * sample_width))
    return SimpleNamespace(
        frame_data=b"\x00" * num_bytes,
        sample_rate=sample_rate,
        sample_width=sample_width,
    )


class FakeSTTModel(STTModel):
    def __init__(self):
        super().__init__("fake-stt")
        self.options: dict[str, str | None] | None = None
        self.call_count = 0

    def transcribe(self, audio, *, language=None, prompt=None):
        self.call_count += 1
        self.options = {"language": language, "prompt": prompt}
        return "transcribed text"


class BasicSTTModel(STTModel):
    def __init__(self):
        super().__init__("basic-stt")

    def transcribe(self, audio):
        return "transcribed text"


class FakeTTSModel(TTSModel):
    def __init__(self):
        super().__init__("fake-tts")

    def synthesize(self, text, voice):
        yield b"\x00\x00" * 4800


class ThreadBoundTTSModel(TTSModel):
    def __init__(self):
        super().__init__("thread-bound-tts")
        self.lock = threading.RLock()

    def synthesize(self, text, voice):
        with self.lock:
            for _ in range(3):
                yield b"\x00\x00" * 1200


class FakeHost:
    def __init__(self, stt_model: STTModel, tts_model: TTSModel, *, max_concurrent_requests: int | None = None):
        self.stt_model = stt_model
        self.tts_model = tts_model
        self.embedding_model = None
        self.plugins: list[object] = []
        self.failed_plugins: list[object] = []
        self.request_limiter = (
            PriorityConcurrencyLimiter(max_concurrent_requests) if max_concurrent_requests is not None else None
        )
        self.model_pools = {
            "stt": ModelPool([stt_model]),
            "tts": ModelPool([tts_model]),
            "embedding": None,
        }

    def model_list(self) -> list[object]:
        return []


class AudioEndpointTests(unittest.TestCase):
    def test_speech_keeps_stream_on_same_worker_thread(self) -> None:
        model = ThreadBoundTTSModel()
        current = FakeHost(FakeSTTModel(), model)
        with patch("app.main.host", current), patch("app.main.settings", {"tts": {"provider": "thread-bound-tts"}}):
            app.state.settings = {}
            client = TestClient(app)
            for _ in range(2):
                response = client.post(
                    "/v1/audio/speech",
                    json={"model": "thread-bound-tts", "voice": "test", "input": "Hello", "response_format": "pcm"},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(len(response.content), 7200)

    def test_transcription_forwards_supported_hints_and_returns_text(self) -> None:
        stt_model = FakeSTTModel()
        host = FakeHost(stt_model, FakeTTSModel())
        with (
            patch("app.main.host", host),
            patch("app.main.settings", {"stt": {"provider": "fake-stt"}}),
            patch("app.main.decode_upload_to_audio_data", return_value=object()),
        ):
            app.state.settings = {}
            client = TestClient(app)
            response = client.post(
                "/v1/audio/transcriptions",
                data={"model": "fake-stt", "language": "de", "prompt": "Commander", "response_format": "text"},
                files={"file": ("speech.wav", b"audio", "audio/wav")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "text/plain; charset=utf-8")
        self.assertEqual(response.text, "transcribed text")
        self.assertEqual(stt_model.options, {"language": "de", "prompt": "Commander"})

    def test_transcription_rejects_hints_unsupported_by_plugin(self) -> None:
        host = FakeHost(BasicSTTModel(), FakeTTSModel())
        with (
            patch("app.main.host", host),
            patch("app.main.settings", {"stt": {"provider": "basic-stt"}}),
            patch("app.main.decode_upload_to_audio_data", return_value=object()),
        ):
            app.state.settings = {}
            client = TestClient(app)
            response = client.post(
                "/v1/audio/transcriptions",
                data={"model": "basic-stt", "language": "de"},
                files={"file": ("speech.wav", b"audio", "audio/wav")},
            )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], "STT model does not support: language")

    def test_transcription_ignores_prompt_for_plugins_without_hint_support(self) -> None:
        host = FakeHost(BasicSTTModel(), FakeTTSModel())
        with (
            patch("app.main.host", host),
            patch("app.main.settings", {"stt": {"provider": "basic-stt"}}),
            patch("app.main.decode_upload_to_audio_data", return_value=object()),
        ):
            app.state.settings = {}
            client = TestClient(app)
            response = client.post(
                "/v1/audio/transcriptions",
                data={"model": "basic-stt", "prompt": "Commander"},
                files={"file": ("speech.wav", b"audio", "audio/wav")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"text": "transcribed text"})

    def test_speech_applies_requested_speed(self) -> None:
        host = FakeHost(FakeSTTModel(), FakeTTSModel())
        with patch("app.main.host", host), patch("app.main.settings", {"tts": {"provider": "fake-tts"}}):
            app.state.settings = {}
            client = TestClient(app)
            response = client.post(
                "/v1/audio/speech",
                json={"model": "fake-tts", "voice": "test", "input": "Test", "response_format": "pcm", "speed": 2},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "audio/pcm")
        self.assertGreater(len(response.content), 0)
        self.assertLess(len(response.content), 9600)
        released_model = host.model_pools["tts"].acquire(timeout=0.1)
        self.assertIs(released_model, host.tts_model)
        host.model_pools["tts"].release(released_model)

    def test_transcription_rejects_oversized_audio_before_inference_or_slot_acquire(self) -> None:
        stt_model = FakeSTTModel()
        host = FakeHost(stt_model, FakeTTSModel(), max_concurrent_requests=1)
        oversized_audio = _fake_audio_data(65.0)
        with (
            patch("app.main.host", host),
            patch("app.main.settings", {"stt": {}, "max_stt_audio_sec": 60.0}),
            patch("app.main.decode_upload_to_audio_data", return_value=oversized_audio),
            patch(
                "app.main._acquire_inference_slot_async",
                side_effect=AssertionError("Slot acquisition should not be attempted for oversized audio"),
            ),
        ):
            app.state.settings = {}
            client = TestClient(app)

            openai_resp = client.post(
                "/v1/audio/transcriptions",
                files={"file": ("long.wav", b"audio", "audio/wav")},
            )
            custom_resp = client.post(
                "/api/v1/stt/fake-plugin",
                files={"file": ("long.wav", b"audio", "audio/wav")},
            )

        for resp in (openai_resp, custom_resp):
            self.assertEqual(resp.status_code, 413)
            self.assertEqual(
                resp.json()["detail"],
                "Audio duration (65.0s) exceeds maximum allowed (60.0s)",
            )
        self.assertEqual(stt_model.call_count, 0)
        assert host.request_limiter is not None
        self.assertEqual(host.request_limiter.active, 0)
        self.assertEqual(host.request_limiter.waiting, 0)
        released_model = host.model_pools["stt"].acquire(timeout=0.1)
        self.assertIs(released_model, stt_model)
        host.model_pools["stt"].release(released_model)

    def test_transcription_allows_short_audio_and_zero_disables_duration_limit(self) -> None:
        stt_model = FakeSTTModel()
        host = FakeHost(stt_model, FakeTTSModel(), max_concurrent_requests=1)
        short_audio = _fake_audio_data(10.0)
        with (
            patch("app.main.host", host),
            patch("app.main.settings", {"stt": {}, "max_stt_audio_sec": 60.0}),
            patch("app.main.decode_upload_to_audio_data", return_value=short_audio),
        ):
            app.state.settings = {}
            client = TestClient(app)

            openai_resp = client.post(
                "/v1/audio/transcriptions",
                files={"file": ("short.wav", b"audio", "audio/wav")},
            )
            custom_resp = client.post(
                "/api/v1/stt/fake-plugin",
                files={"file": ("short.wav", b"audio", "audio/wav")},
            )

        self.assertEqual(openai_resp.status_code, 200)
        self.assertEqual(openai_resp.json(), {"text": "transcribed text"})
        self.assertEqual(custom_resp.status_code, 200)
        self.assertEqual(custom_resp.json()["text"], "transcribed text")
        self.assertEqual(stt_model.call_count, 2)

        long_audio = _fake_audio_data(65.0)
        with (
            patch("app.main.host", host),
            patch("app.main.settings", {"stt": {}, "max_stt_audio_sec": 0}),
            patch("app.main.decode_upload_to_audio_data", return_value=long_audio),
        ):
            app.state.settings = {}
            client = TestClient(app)

            openai_resp = client.post(
                "/v1/audio/transcriptions",
                files={"file": ("long.wav", b"audio", "audio/wav")},
            )
            custom_resp = client.post(
                "/api/v1/stt/fake-plugin",
                files={"file": ("long.wav", b"audio", "audio/wav")},
            )

        self.assertEqual(openai_resp.status_code, 200)
        self.assertEqual(custom_resp.status_code, 200)
        self.assertEqual(stt_model.call_count, 4)

    def test_health_exposes_max_stt_audio_sec(self) -> None:
        host = FakeHost(FakeSTTModel(), FakeTTSModel())
        with (
            patch("app.main.host", host),
            patch("app.main.settings", {"stt": {}, "tts": {}, "embedding": {}, "max_stt_audio_sec": 45.0}),
        ):
            app.state.settings = {}
            client = TestClient(app)
            response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["max_stt_audio_sec"], 45.0)


if __name__ == "__main__":
    unittest.main()
