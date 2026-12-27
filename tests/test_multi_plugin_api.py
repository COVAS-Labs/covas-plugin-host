from __future__ import annotations

import json
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import jwt
from fastapi.testclient import TestClient

from app.main import app
from app.plugin_loader import PluginHost


SECRET = "0123456789abcdef0123456789abcdef"


def _make_token() -> str:
    return jwt.encode(
        {"sub": str(uuid4()), "iat": int(time.time()), "rpm": 120},
        SECRET,
        algorithm="HS256",
    )


def _write_test_plugins(root: Path) -> None:
    # Plugin A: Phonon-like TTS with voice_settings_config (including blocked voice_file) + STT
    plugin_a = root / "cn-plugin-alpha-voice"
    plugin_a.mkdir()
    (plugin_a / "__init__.py").write_text("", encoding="utf-8")
    (plugin_a / "manifest.json").write_text(
        json.dumps(
            {
                "guid": "alpha-guid",
                "name": "Alpha Voice Plugin",
                "version": "1.0.0",
                "entrypoint": "alpha_plugin.py",
            }
        ),
        encoding="utf-8",
    )
    (plugin_a / "alpha_plugin.py").write_text(
        textwrap.dedent(
            """
            from lib.Models import STTModel, TTSModel
            from lib.PluginBase import PluginBase
            from lib.PluginSettingDefinitions import (
                ModelProviderDefinition,
                NumericalSetting,
                SelectOption,
                SelectSetting,
                SettingsGrid,
                TextSetting,
            )

            class AlphaTTS(TTSModel):
                def __init__(self, settings):
                    super().__init__("shared-tts")
                    self.init_settings = dict(settings)
                    self.last_call = None

                def synthesize(self, text, voice):
                    self.last_call = ("legacy", text, voice)
                    yield b"\\x00\\x00" * 1200

                def synthesize_with_settings(self, text, voice_settings):
                    self.last_call = ("settings", text, dict(voice_settings))
                    yield b"\\x01\\x00" * 1200

            class AlphaSTT(STTModel):
                def __init__(self):
                    super().__init__("alpha-stt")
                    self.last_kwargs = None

                def transcribe(self, audio, *, language=None, prompt=None):
                    self.last_kwargs = {"language": language, "prompt": prompt}
                    return f"alpha:{language or 'auto'}"

            class AlphaPlugin(PluginBase):
                def __init__(self, manifest):
                    super().__init__(manifest)
                    self.model_providers = [
                        ModelProviderDefinition(
                            kind="tts",
                            id="shared-tts",
                            label="Alpha TTS",
                            settings_config=[],
                            voice_settings_config=[
                                SettingsGrid(
                                    key="voice",
                                    label="Alpha Voice",
                                    fields=[
                                        SelectSetting(
                                            key="language",
                                            label="Language",
                                            type="select",
                                            readonly=False,
                                            placeholder=None,
                                            default_value="en",
                                            multi_select=False,
                                            select_options=[
                                                SelectOption(key="en", label="English", value="en", disabled=False),
                                                SelectOption(key="de", label="German", value="de", disabled=False),
                                            ],
                                        ),
                                        SelectSetting(
                                            key="voice",
                                            label="Voice",
                                            type="select",
                                            readonly=False,
                                            placeholder=None,
                                            default_value="default",
                                            multi_select=False,
                                            select_options=[
                                                SelectOption(key="default", label="Default", value="default", disabled=False),
                                                SelectOption(key="zoey", label="Zoey", value="Zoey", disabled=False),
                                            ],
                                        ),
                                        TextSetting(
                                            key="voice_file",
                                            label="Custom voice file",
                                            type="text",
                                            readonly=False,
                                            placeholder="",
                                            default_value="",
                                            max_length=None,
                                            min_length=None,
                                            hidden=False,
                                        ),
                                        NumericalSetting(
                                            key="duration_delta",
                                            label="Duration delta",
                                            type="number",
                                            readonly=False,
                                            placeholder="0",
                                            default_value=0.0,
                                            min_value=-0.5,
                                            max_value=0.5,
                                            step=0.05,
                                        ),
                                    ],
                                )
                            ],
                        ),
                        ModelProviderDefinition(
                            kind="stt",
                            id="alpha-stt",
                            label="Alpha STT",
                            settings_config=[],
                        ),
                    ]

                def create_model(self, provider_id, settings):
                    if provider_id == "shared-tts":
                        return AlphaTTS(settings)
                    if provider_id == "alpha-stt":
                        return AlphaSTT()
                    raise ValueError(provider_id)
            """
        ),
        encoding="utf-8",
    )

    # Plugin B: Second TTS plugin sharing provider id "shared-tts" (legacy synthesize-only) + Embedding
    plugin_b = root / "cn-plugin-beta-pack"
    plugin_b.mkdir()
    (plugin_b / "__init__.py").write_text("", encoding="utf-8")
    (plugin_b / "manifest.json").write_text(
        json.dumps(
            {
                "guid": "beta-guid",
                "name": "Beta Pack",
                "version": "1.0.0",
                "entrypoint": "beta_plugin.py",
            }
        ),
        encoding="utf-8",
    )
    (plugin_b / "beta_plugin.py").write_text(
        textwrap.dedent(
            """
            from lib.Models import EmbeddingModel, TTSModel
            from lib.PluginBase import PluginBase
            from lib.PluginSettingDefinitions import ModelProviderDefinition

            class BetaTTS(TTSModel):
                def __init__(self):
                    super().__init__("shared-tts")
                    self.last_call = None

                def synthesize(self, text, voice):
                    self.last_call = (text, voice)
                    yield b"\\x02\\x00" * 1200

            class BetaEmbedding(EmbeddingModel):
                def __init__(self):
                    super().__init__("beta-emb")

                def create_embedding(self, input_text):
                    return ("beta-emb", [0.25, 0.75, 1.0])

            class BetaPlugin(PluginBase):
                def __init__(self, manifest):
                    super().__init__(manifest)
                    self.model_providers = [
                        ModelProviderDefinition(kind="tts", id="shared-tts", label="Beta TTS", settings_config=[]),
                        ModelProviderDefinition(kind="embedding", id="beta-emb", label="Beta Emb", settings_config=[]),
                    ]

                def create_model(self, provider_id, settings):
                    if provider_id == "shared-tts":
                        return BetaTTS()
                    if provider_id == "beta-emb":
                        return BetaEmbedding()
                    raise ValueError(provider_id)
            """
        ),
        encoding="utf-8",
    )


class MultiPluginApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _write_test_plugins(Path(self._tmp.name))

        self.host_settings = {
            "max_concurrent_requests": 4,
            "auth": {"jwt_secret": SECRET, "jwt_algorithms": ["HS256"]},
            "defaults": {
                "tts": "alpha-voice/shared-tts",
                "stt": "alpha-voice/alpha-stt",
                "embedding": "beta-pack/beta-emb",
            },
            "plugins": {
                "alpha-voice": {
                    "guid": "alpha-guid",
                    "settings": {"language": "en", "voice": "default"},
                    "providers": {
                        "shared-tts": {"enabled": True, "concurrency": 2, "response_format": "pcm"},
                        "alpha-stt": {"enabled": True, "concurrency": 1},
                    },
                },
                "beta-pack": {
                    "guid": "beta-guid",
                    "providers": {
                        "shared-tts": {"enabled": True, "concurrency": 1, "voice": "narrator", "response_format": "pcm"},
                        "beta-emb": {"enabled": True, "concurrency": 1},
                    },
                },
            },
        }
        self.plugin_host = PluginHost(self._tmp.name, self.host_settings).load()
        self.assertEqual(self.plugin_host.failed_plugins, [])
        self.auth_headers = {"Authorization": f"Bearer {_make_token()}"}

    def test_catalog_and_schema_require_auth_and_strip_blocked_fields(self) -> None:
        with patch("app.main.host", self.plugin_host), patch("app.main.settings", self.host_settings):
            app.state.settings = self.host_settings
            client = TestClient(app)

            # Unauthenticated discovery is blocked
            self.assertEqual(client.get("/api/v1/catalog").status_code, 401)
            self.assertEqual(client.get("/api/v1/tts/alpha-voice/shared-tts/schema").status_code, 401)

            # Authenticated catalog exposes all loaded providers with sanitized voice_settings_config
            cat_resp = client.get("/api/v1/catalog", headers=self.auth_headers)
            self.assertEqual(cat_resp.status_code, 200)
            cat = cat_resp.json()
            self.assertEqual(cat["defaults"]["tts"], "alpha-voice/shared-tts")
            ids = {p["id"] for p in cat["providers"]}
            self.assertEqual(
                ids,
                {
                    "alpha-voice/shared-tts",
                    "alpha-voice/alpha-stt",
                    "beta-pack/shared-tts",
                    "beta-pack/beta-emb",
                },
            )

            schema_resp = client.get("/api/v1/tts/alpha-voice/shared-tts/schema", headers=self.auth_headers)
            self.assertEqual(schema_resp.status_code, 200)
            schema_doc = schema_resp.json()
            field_keys = [f["key"] for g in schema_doc["voice_settings_config"] for f in g["fields"]]
            self.assertEqual(field_keys, ["language", "voice", "duration_delta"])
            self.assertNotIn("voice_file", field_keys)
            self.assertNotIn("voice_file", schema_doc["voice_settings_schema"]["properties"])

    def test_custom_tts_voice_settings_validation_and_dispatch(self) -> None:
        with patch("app.main.host", self.plugin_host), patch("app.main.settings", self.host_settings):
            app.state.settings = self.host_settings
            client = TestClient(app)

            # Valid custom TTS with per-plugin voice settings
            resp = client.post(
                "/api/v1/tts/alpha-voice/shared-tts",
                headers=self.auth_headers,
                json={
                    "text": "Frameshift drive charging",
                    "voice_settings": {"language": "de", "voice": "Zoey", "duration_delta": -0.2},
                    "response_format": "pcm",
                },
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("x-provider-id"), "alpha-voice/shared-tts")
            self.assertEqual(resp.headers.get("x-audio-sample-rate"), "24000")
            alpha_model = self.plugin_host.get_provider("tts", "alpha-voice", "shared-tts").primary_model
            self.assertEqual(
                alpha_model.last_call,
                ("settings", "Frameshift drive charging", {"language": "de", "voice": "Zoey", "duration_delta": -0.2}),
            )

            # Blocked file-path field rejected with 422
            blocked_resp = client.post(
                "/api/v1/tts/alpha-voice/shared-tts",
                headers=self.auth_headers,
                json={"text": "Hi", "voice_settings": {"voice_file": "/etc/passwd"}},
            )
            self.assertEqual(blocked_resp.status_code, 422)
            self.assertIn("not allowed", blocked_resp.json()["detail"])

            # Out-of-bounds number rejected with 422
            bounds_resp = client.post(
                "/api/v1/tts/alpha-voice/shared-tts",
                headers=self.auth_headers,
                json={"text": "Hi", "voice_settings": {"duration_delta": 3.0}},
            )
            self.assertEqual(bounds_resp.status_code, 422)

            # Invalid select option rejected with 422
            bad_opt_resp = client.post(
                "/api/v1/tts/alpha-voice/shared-tts",
                headers=self.auth_headers,
                json={"text": "Hi", "voice_settings": {"language": "klingon"}},
            )
            self.assertEqual(bad_opt_resp.status_code, 422)

            # Second TTS plugin (beta-pack/shared-tts) dispatches cleanly to legacy synthesize()
            beta_resp = client.post(
                "/api/v1/tts/beta-pack/shared-tts",
                headers=self.auth_headers,
                json={"text": "Beta line", "voice_settings": {"voice": "captain"}},
            )
            self.assertEqual(beta_resp.status_code, 200)
            beta_model = self.plugin_host.get_provider("tts", "beta-pack", "shared-tts").primary_model
            self.assertEqual(beta_model.last_call, ("Beta line", "captain"))

    def test_custom_stt_and_embeddings_endpoints(self) -> None:
        class FakeAudio:
            frame_data = b"\x00\x00" * 16000 * 2  # 2.0s @ 16kHz 16-bit mono
            sample_rate = 16000
            sample_width = 2

        with (
            patch("app.main.host", self.plugin_host),
            patch("app.main.settings", self.host_settings),
            patch("app.main.decode_upload_to_audio_data", return_value=FakeAudio()),
        ):
            app.state.settings = self.host_settings
            client = TestClient(app)

            stt_resp = client.post(
                "/api/v1/stt/alpha-voice/alpha-stt",
                headers=self.auth_headers,
                data={"settings": json.dumps({"language": "de", "prompt": "Elite"})},
                files={"file": ("clip.wav", b"wav", "audio/wav")},
            )
            self.assertEqual(stt_resp.status_code, 200)
            self.assertEqual(stt_resp.headers.get("x-audio-duration-sec"), "2.0")
            self.assertEqual(
                stt_resp.json(),
                {"text": "alpha:de", "provider": "alpha-voice/alpha-stt", "audio_duration_sec": 2.0},
            )

            emb_resp = client.post(
                "/api/v1/embeddings/beta-pack/beta-emb",
                headers=self.auth_headers,
                json={"input": ["hello", "world"]},
            )
            self.assertEqual(emb_resp.status_code, 200)
            self.assertEqual(
                emb_resp.json(),
                {
                    "provider": "beta-pack/beta-emb",
                    "model": "beta-emb",
                    "dimensions": 3,
                    "embeddings": [[0.25, 0.75, 1.0], [0.25, 0.75, 1.0]],
                },
            )

    def test_openai_compatible_disambiguation_and_voice_settings_bridge(self) -> None:
        with patch("app.main.host", self.plugin_host), patch("app.main.settings", self.host_settings):
            app.state.settings = self.host_settings
            client = TestClient(app)

            # /v1/models lists canonical plugin/model IDs
            models_resp = client.get("/v1/models", headers=self.auth_headers)
            self.assertEqual(models_resp.status_code, 200)
            model_ids = {m["id"] for m in models_resp.json()["data"]}
            self.assertIn("alpha-voice/shared-tts", model_ids)
            self.assertIn("beta-pack/shared-tts", model_ids)

            # Ambiguous bare "shared-tts" returns 409 Conflict instructing plugin/model format
            ambig_resp = client.post(
                "/v1/audio/speech",
                headers=self.auth_headers,
                json={"model": "shared-tts", "input": "Ambiguous", "voice": "default"},
            )
            self.assertEqual(ambig_resp.status_code, 409)
            self.assertIn("<plugin>/<model>", ambig_resp.json()["detail"])

            # Qualified plugin/model + optional voice_settings bridge works on /v1/audio/speech
            ok_resp = client.post(
                "/v1/audio/speech",
                headers=self.auth_headers,
                json={
                    "model": "alpha-voice/shared-tts",
                    "input": "Bridge works",
                    "voice": "Zoey",
                    "voice_settings": {"language": "de", "duration_delta": 0.1},
                    "response_format": "pcm",
                },
            )
            self.assertEqual(ok_resp.status_code, 200)
            alpha_model = self.plugin_host.get_provider("tts", "alpha-voice", "shared-tts").primary_model
            self.assertEqual(
                alpha_model.last_call,
                ("settings", "Bridge works", {"language": "de", "voice": "Zoey", "duration_delta": 0.1}),
            )

            # Blocked voice_file is also rejected on /v1/audio/speech
            blocked_oai = client.post(
                "/v1/audio/speech",
                headers=self.auth_headers,
                json={
                    "model": "alpha-voice/shared-tts",
                    "input": "Blocked",
                    "voice_settings": {"voice_file": "/etc/passwd"},
                },
            )
            self.assertEqual(blocked_oai.status_code, 422)


if __name__ == "__main__":
    unittest.main()
