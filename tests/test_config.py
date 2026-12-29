from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config import load_settings


class ConfigTests(unittest.TestCase):
    def test_load_settings_merges_file_and_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "settings.json"
            settings_file.write_text(
                json.dumps(
                    {
                        "tts": {"voice": "selfie"},
                        "plugin_settings": {"plugin-guid": {"value": 1}},
                    }
                ),
                encoding="utf-8",
            )

            env = {
                "COVAS_SETTINGS_FILE": str(settings_file),
                "COVAS_TTS_VOICE": "nova",
                "COVAS_PLUGIN_SETTINGS_JSON": json.dumps({"plugin-guid": {"other": 2}}),
            }
            with patch.dict(os.environ, env, clear=False):
                settings = load_settings()

        self.assertEqual(settings["tts"]["voice"], "nova")
        self.assertEqual(settings["plugin_settings"]["plugin-guid"]["value"], 1)
        self.assertEqual(settings["plugin_settings"]["plugin-guid"]["other"], 2)

    def test_defaults_do_not_select_or_configure_plugins(self) -> None:
        with patch.dict(os.environ, {"COVAS_SETTINGS_FILE": "/missing/settings.json"}, clear=True):
            settings = load_settings()

        self.assertEqual(settings["plugins_dir"], "/app/plugins")
        self.assertEqual(settings["max_stt_audio_sec"], 60.0)
        self.assertEqual(settings["stt"], {})
        self.assertEqual(settings["tts"], {})
        self.assertEqual(settings["embedding"], {})
        self.assertEqual(settings["plugin_settings"], {})

    def test_max_stt_audio_sec_env_override_and_file_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            unset_file = Path(tmp) / "unset.json"
            unset_file.write_text(json.dumps({}), encoding="utf-8")

            with patch.dict(
                os.environ,
                {"COVAS_SETTINGS_FILE": str(unset_file), "STT_MAX_AUDIO_SEC": "45.5"},
                clear=True,
            ):
                settings = load_settings()
            self.assertEqual(settings["max_stt_audio_sec"], 45.5)

            with patch.dict(
                os.environ,
                {"COVAS_SETTINGS_FILE": str(unset_file), "STT_MAX_AUDIO_SEC": "0"},
                clear=True,
            ):
                settings = load_settings()
            self.assertEqual(settings["max_stt_audio_sec"], 0.0)

            configured_file = Path(tmp) / "configured.json"
            configured_file.write_text(json.dumps({"max_stt_audio_sec": 30}), encoding="utf-8")
            with patch.dict(
                os.environ,
                {"COVAS_SETTINGS_FILE": str(configured_file), "STT_MAX_AUDIO_SEC": "90"},
                clear=True,
            ):
                settings = load_settings()
            self.assertEqual(settings["max_stt_audio_sec"], 30.0)

            disabled_file = Path(tmp) / "disabled.json"
            disabled_file.write_text(json.dumps({"max_stt_audio_sec": 0}), encoding="utf-8")
            with patch.dict(
                os.environ,
                {"COVAS_SETTINGS_FILE": str(disabled_file), "STT_MAX_AUDIO_SEC": "90"},
                clear=True,
            ):
                settings = load_settings()
            self.assertEqual(settings["max_stt_audio_sec"], 0.0)

    def test_invalid_max_stt_audio_sec_rejected(self) -> None:
        invalid_file_values = [-1, -0.5, True, False, "60", None, []]
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "settings.json"
            for bad_value in invalid_file_values:
                with self.subTest(file_value=bad_value):
                    settings_file.write_text(
                        json.dumps({"max_stt_audio_sec": bad_value}),
                        encoding="utf-8",
                    )
                    with patch.dict(os.environ, {"COVAS_SETTINGS_FILE": str(settings_file)}, clear=True):
                        with self.assertRaises(ValueError):
                            load_settings()

            for raw_json in ('{"max_stt_audio_sec": NaN}', '{"max_stt_audio_sec": Infinity}', '{"max_stt_audio_sec": -Infinity}'):
                with self.subTest(raw_json=raw_json):
                    settings_file.write_text(raw_json, encoding="utf-8")
                    with patch.dict(os.environ, {"COVAS_SETTINGS_FILE": str(settings_file)}, clear=True):
                        with self.assertRaises(ValueError):
                            load_settings()

        for bad_env in ("-1", "-0.1", "true", "false", "abc", "nan", "inf", "-inf"):
            with self.subTest(env_value=bad_env):
                with patch.dict(
                    os.environ,
                    {"COVAS_SETTINGS_FILE": "/missing/settings.json", "STT_MAX_AUDIO_SEC": bad_env},
                    clear=True,
                ):
                    with self.assertRaises(ValueError):
                        load_settings()


if __name__ == "__main__":
    unittest.main()
