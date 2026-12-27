from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
import textwrap
import time
import unittest
from uuid import uuid4

import jwt
from fastapi.testclient import TestClient

from app import main
from app.plugin_loader import PluginHost
from lib.PluginSettingDefinitions import PluginFile


SECRET = "test-jwt-secret-for-file-settings-tests-32-chars"


def _write_file_tts_plugin(plugins_dir: Path) -> None:
    plugin_dir = plugins_dir / "cn-plugin-file-tts"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "manifest.json").write_text(
        json.dumps(
            {
                "guid": "44444444-4444-4444-4444-444444444444",
                "name": "File TTS Plugin",
                "version": "1.0.0",
                "author": "test",
                "repository": "",
                "description": "TTS plugin with FileSetting",
                "entrypoint": "plugin.py",
            }
        ),
        encoding="utf-8",
    )
    (plugin_dir / "plugin.py").write_text(
        textwrap.dedent(
            """
            from lib.Models import TTSModel
            from lib.PluginBase import PluginBase
            from lib.PluginSettingDefinitions import PluginFile

            class FileVoiceTTS(TTSModel):
                def __init__(self, init_config_file=None):
                    super().__init__("file-tts")
                    self.init_config_file = init_config_file
                    self.last_voice_file = None
                    self.last_file_bytes = None
                    self.last_temp_file_bytes = None

                def synthesize(self, text, voice):
                    yield b"\\x01\\x02" * 4

                def synthesize_with_settings(self, text, settings):
                    vf = settings.get("voice_file")
                    self.last_voice_file = vf
                    if isinstance(vf, PluginFile):
                        self.last_file_bytes = vf.read_bytes()
                        with vf.as_temp_path() as tmp_path:
                            self.last_temp_file_bytes = tmp_path.read_bytes()
                    else:
                        self.last_file_bytes = None
                        self.last_temp_file_bytes = None
                    yield b"\\x01\\x02" * 4

            class FileTTSPlugin(PluginBase):
                def __init__(self, plugin_manifest):
                    super().__init__(plugin_manifest)
                    self.model_providers = [
                        {
                            "kind": "tts",
                            "id": "file-tts",
                            "label": "File TTS",
                            "settings_config": [
                                {
                                    "key": "global",
                                    "label": "Global",
                                    "fields": [
                                        {
                                            "key": "server_config_file",
                                            "label": "Server Config",
                                            "type": "file",
                                            "readonly": False,
                                            "placeholder": None,
                                            "default_value": None,
                                            "allowed_extensions": [".json"],
                                        }
                                    ],
                                }
                            ],
                            "voice_settings_config": [
                                {
                                    "key": "voice",
                                    "label": "Voice",
                                    "fields": [
                                        {
                                            "key": "voice",
                                            "label": "Preset Voice",
                                            "type": "select",
                                            "readonly": False,
                                            "placeholder": None,
                                            "default_value": "default",
                                            "multi_select": False,
                                            "select_options": [
                                                {"key": "default", "label": "Default", "value": "default", "disabled": False},
                                            ],
                                        },
                                        {
                                            "key": "voice_file",
                                            "label": "Custom Voice File",
                                            "type": "file",
                                            "readonly": False,
                                            "placeholder": None,
                                            "default_value": "/server/secret/default.safetensors",
                                            "max_size_bytes": 4096,
                                            "allowed_extensions": [".safetensors", ".wav"],
                                            "filename_patterns": ["voice_*"],
                                        },
                                        {
                                            "key": "other_file",
                                            "label": "Other File",
                                            "type": "file",
                                            "readonly": False,
                                            "placeholder": None,
                                            "default_value": None,
                                        },
                                    ],
                                }
                            ],
                        }
                    ]

                def create_model(self, provider_id, settings):
                    return FileVoiceTTS(settings.get("server_config_file"))
            """
        ),
        encoding="utf-8",
    )


class FileSettingsHostTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.plugins_dir = Path(self._tmp.name) / "plugins"
        self.plugins_dir.mkdir()
        _write_file_tts_plugin(self.plugins_dir)
        self.server_cfg_file = Path(self._tmp.name) / "server.json"
        self.server_cfg_file.write_text('{"loaded": true}', encoding="utf-8")

        self._orig_host = main.host
        self._orig_settings = main.settings
        self.token = jwt.encode(
            {"sub": str(uuid4()), "iat": int(time.time()), "rpm": 100},
            SECRET,
            algorithm="HS256",
        )
        self.headers = {"Authorization": f"Bearer {self.token}"}

    def tearDown(self) -> None:
        main.host = self._orig_host
        main.settings = self._orig_settings
        self._tmp.cleanup()

    def _load_host(self, voice_files_cfg: dict | None = None) -> tuple[TestClient, PluginHost]:
        provider_cfg: dict = {"enabled": True, "concurrency": 1, "response_format": "pcm"}
        if voice_files_cfg is not None:
            provider_cfg["voice_settings"] = {"files": voice_files_cfg}
        settings = {
            "plugins_dir": str(self.plugins_dir),
            "auth": {"enabled": True, "jwt_secret": SECRET, "default_rpm": 100},
            "plugins": {
                "file-tts": {
                    "settings": {"server_config_file": str(self.server_cfg_file)},
                    "providers": {"file-tts": provider_cfg},
                }
            },
        }
        loaded = PluginHost(str(self.plugins_dir), settings).load()
        main.settings = settings
        main.host = loaded
        return TestClient(main.app), loaded

    def test_file_settings_are_blocked_by_default_and_server_files_hydrated(self) -> None:
        client, loaded = self._load_host(voice_files_cfg=None)
        model = loaded.loaded_providers[("file-tts", "file-tts")].primary_model
        # Server-owned global FileSetting is hydrated into a PluginFile handle for create_model().
        self.assertIsInstance(model.init_config_file, PluginFile)
        self.assertEqual(model.init_config_file.read_text(), '{"loaded": true}')

        # Neither `voice_file` nor `other_file` appears in /api/v1/catalog by default.
        catalog = client.get("/api/v1/catalog", headers=self.headers).json()
        entry = catalog["providers"][0]
        field_keys = [f["key"] for g in entry["voice_settings_config"] for f in g["fields"]]
        self.assertEqual(field_keys, ["voice"])

        # Attempting to send a blocked `file` setting returns 422.
        resp = client.post(
            "/api/v1/tts/file-tts/file-tts",
            headers=self.headers,
            json={
                "text": "Hello",
                "voice_settings": {
                    "voice_file": {
                        "filename": "voice_a.safetensors",
                        "content_base64": base64.b64encode(b"abc").decode("ascii"),
                    }
                },
            },
        )
        self.assertEqual(resp.status_code, 422)

    def test_exposed_object_format_enforces_strictest_restrictions_and_blocks_paths(self) -> None:
        client, loaded = self._load_host(
            voice_files_cfg={
                "voice_file": {
                    "enabled": True,
                    "format": "object",
                    "max_size_bytes": 32,
                    "allowed_extensions": [".safetensors"],
                }
            }
        )
        catalog = client.get("/api/v1/catalog", headers=self.headers).json()
        entry = catalog["providers"][0]
        fields = {f["key"]: f for g in entry["voice_settings_config"] for f in g["fields"]}
        self.assertEqual(set(fields), {"voice", "voice_file"})
        # Server-local default path is NEVER leaked in catalog!
        self.assertIsNone(fields["voice_file"]["default_value"])
        self.assertEqual(fields["voice_file"]["api_format"], "object")
        self.assertEqual(fields["voice_file"]["max_size_bytes"], 32)
        self.assertEqual(fields["voice_file"]["allowed_extensions"], [".safetensors"])

        # Rejects local path field injection.
        path_resp = client.post(
            "/api/v1/tts/file-tts/file-tts",
            headers=self.headers,
            json={
                "text": "Hello",
                "voice_settings": {
                    "voice_file": {
                        "path": "/etc/passwd",
                        "filename": "voice_a.safetensors",
                        "content_base64": base64.b64encode(b"abc").decode("ascii"),
                    }
                },
            },
        )
        self.assertEqual(path_resp.status_code, 422)

        # Rejects wrong format (raw base64 string when only 'object' is enabled).
        wrong_fmt = client.post(
            "/api/v1/tts/file-tts/file-tts",
            headers=self.headers,
            json={"text": "Hello", "voice_settings": {"voice_file": base64.b64encode(b"abc").decode("ascii")}},
        )
        self.assertEqual(wrong_fmt.status_code, 422)

        # Rejects plugin pattern violation (`other.safetensors` doesn't match `voice_*`).
        bad_pattern = client.post(
            "/api/v1/tts/file-tts/file-tts",
            headers=self.headers,
            json={
                "text": "Hello",
                "voice_settings": {
                    "voice_file": {
                        "filename": "other.safetensors",
                        "content_base64": base64.b64encode(b"abc").decode("ascii"),
                    }
                },
            },
        )
        self.assertEqual(bad_pattern.status_code, 422)

        # Rejects host stricter extension (.wav allowed by plugin, blocked by host).
        bad_ext = client.post(
            "/api/v1/tts/file-tts/file-tts",
            headers=self.headers,
            json={
                "text": "Hello",
                "voice_settings": {
                    "voice_file": {
                        "filename": "voice_a.wav",
                        "content_base64": base64.b64encode(b"abc").decode("ascii"),
                    }
                },
            },
        )
        self.assertEqual(bad_ext.status_code, 422)

        # Rejects host stricter max_size_bytes (40 > 32).
        too_big = client.post(
            "/api/v1/tts/file-tts/file-tts",
            headers=self.headers,
            json={
                "text": "Hello",
                "voice_settings": {
                    "voice_file": {
                        "filename": "voice_a.safetensors",
                        "content_base64": base64.b64encode(b"x" * 40).decode("ascii"),
                    }
                },
            },
        )
        self.assertEqual(too_big.status_code, 422)

        # Valid object upload passes a PluginFile handle directly to the plugin!
        ok = client.post(
            "/api/v1/tts/file-tts/file-tts",
            headers=self.headers,
            json={
                "text": "Hello",
                "voice_settings": {
                    "voice_file": {
                        "filename": "voice_custom.safetensors",
                        "content_base64": base64.b64encode(b"TENSOR_OK").decode("ascii"),
                        "mime_type": "application/octet-stream",
                    }
                },
            },
        )
        self.assertEqual(ok.status_code, 200)
        model = loaded.loaded_providers[("file-tts", "file-tts")].primary_model
        self.assertIsInstance(model.last_voice_file, PluginFile)
        self.assertEqual(model.last_voice_file.name, "voice_custom.safetensors")
        self.assertEqual(model.last_file_bytes, b"TENSOR_OK")
        self.assertEqual(model.last_temp_file_bytes, b"TENSOR_OK")

    def test_exposed_base64_data_url_and_multipart_formats(self) -> None:
        client, loaded = self._load_host(
            voice_files_cfg={
                "voice_file": {
                    "enabled": True,
                    "formats": ["base64", "data_url", "multipart"],
                    "max_size_bytes": 128,
                }
            }
        )
        model = loaded.loaded_providers[("file-tts", "file-tts")].primary_model

        # 1. Raw base64 string (synthesizes voice_file.safetensors which matches voice_* & .safetensors).
        b64_resp = client.post(
            "/api/v1/tts/file-tts/file-tts",
            headers=self.headers,
            json={
                "text": "Hello",
                "voice_settings": {"voice_file": base64.b64encode(b"RAW_B64").decode("ascii")},
            },
        )
        self.assertEqual(b64_resp.status_code, 200)
        self.assertEqual(model.last_file_bytes, b"RAW_B64")

        # 2. RFC 2397 data URL with filename parameter.
        data_url = f"data:audio/wav;name=voice_clip.wav;base64,{base64.b64encode(b'WAV_DATA').decode('ascii')}"
        du_resp = client.post(
            "/api/v1/tts/file-tts/file-tts",
            headers=self.headers,
            json={"text": "Hello", "voice_settings": {"voice_file": data_url}},
        )
        self.assertEqual(du_resp.status_code, 200)
        self.assertEqual(model.last_voice_file.name, "voice_clip.wav")
        self.assertEqual(model.last_voice_file.mime_type, "audio/wav")
        self.assertEqual(model.last_file_bytes, b"WAV_DATA")

        # 3. Multipart upload.
        mp_resp = client.post(
            "/api/v1/tts/file-tts/file-tts",
            headers=self.headers,
            data={"payload": json.dumps({"text": "Hello", "response_format": "pcm"})},
            files={"voice_file": ("voice_mp.safetensors", b"MP_BYTES", "application/octet-stream")},
        )
        self.assertEqual(mp_resp.status_code, 200)
        self.assertEqual(model.last_voice_file.name, "voice_mp.safetensors")
        self.assertEqual(model.last_file_bytes, b"MP_BYTES")


if __name__ == "__main__":
    unittest.main()
