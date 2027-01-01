from __future__ import annotations

import json
from pathlib import Path
import tempfile
import textwrap
import unittest

from app.plugin_loader import PluginHost
from app.voice_settings import (
    VoiceSettingsValidationError,
    filter_voice_settings_config,
    parse_exposed_file_policies,
    resolve_effective_voice_settings,
    validate_voice_settings,
)


def _write_dynamic_voice_plugin(plugins_dir: Path) -> None:
    plugin_dir = plugins_dir / "cn-plugin-dynamic-tts"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "manifest.json").write_text(
        json.dumps(
            {
                "guid": "77777777-7777-7777-7777-777777777777",
                "name": "Dynamic Voice TTS",
                "version": "1.0.0",
                "author": "test",
                "repository": "",
                "description": "TTS plugin with per-bundle dynamic voice_settings_config",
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


            def _grids(voices, default_voice):
                return [
                    {
                        "key": "voice",
                        "label": "Voice",
                        "fields": [
                            {
                                "key": "voice",
                                "label": "Voice",
                                "type": "select",
                                "readonly": False,
                                "placeholder": default_voice,
                                "default_value": default_voice,
                                "multi_select": False,
                                "select_options": [
                                    {"key": v, "label": v.title(), "value": v, "disabled": False}
                                    for v in voices
                                ] + [
                                    {"key": "custom", "label": "Custom reference audio", "value": "custom", "disabled": False}
                                ],
                            },
                            {
                                "key": "custom_voice_file",
                                "type": "condition",
                                "condition": {"key": "voice", "operator": "eq", "value": "custom"},
                                "fields": [
                                    {
                                        "key": "voice_file",
                                        "label": "Reference audio file",
                                        "type": "file",
                                        "readonly": False,
                                        "placeholder": None,
                                        "default_value": None,
                                        "allowed_extensions": [".wav"],
                                    }
                                ],
                            },
                        ],
                    }
                ]


            class DynamicTTS(TTSModel):
                def __init__(self, bundle):
                    super().__init__("dynamic-tts")
                    self.bundle = bundle

                def synthesize(self, text, voice):
                    yield b"\\x01\\x02" * 4


            class DynamicVoicePlugin(PluginBase):
                def __init__(self, plugin_manifest):
                    super().__init__(plugin_manifest)
                    self.model_providers = [
                        {
                            "kind": "tts",
                            "id": "dynamic-tts",
                            "label": "Dynamic TTS",
                            "voice_settings_config": _grids(["nova", "selfie"], "nova"),
                        }
                    ]

                def get_voice_settings_config(self, provider_id, settings):
                    bundle = settings.get("language_bundle", "en")
                    if bundle == "edie":
                        return _grids(["edie"], "edie")
                    return _grids(["nova", "selfie", "edie"], "nova")

                def create_model(self, provider_id, settings):
                    return DynamicTTS(settings.get("language_bundle", "en"))
            """
        ),
        encoding="utf-8",
    )


class DynamicVoiceSettingsTests(unittest.TestCase):
    def test_prunes_custom_select_option_when_gated_file_blocked(self) -> None:
        raw_grids = [
            {
                "key": "voice",
                "label": "Voice",
                "fields": [
                    {
                        "key": "voice",
                        "label": "Voice",
                        "type": "select",
                        "readonly": False,
                        "default_value": "custom",
                        "multi_select": False,
                        "select_options": [
                            {"key": "nova", "label": "Nova", "value": "nova", "disabled": False},
                            {"key": "custom", "label": "Custom", "value": "custom", "disabled": False},
                        ],
                    },
                    {
                        "key": "custom_cond",
                        "type": "condition",
                        "condition": {"key": "voice", "operator": "eq", "value": "custom"},
                        "fields": [
                            {
                                "key": "voice_file",
                                "label": "File",
                                "type": "file",
                                "readonly": False,
                                "default_value": None,
                            }
                        ],
                    },
                ],
            }
        ]
        # Default (file blocked): "custom" option is pruned and default_value falls back to "nova".
        filtered = filter_voice_settings_config(raw_grids)
        voice_field = filtered[0]["fields"][0]
        self.assertEqual([o["value"] for o in voice_field["select_options"]], ["nova"])
        self.assertEqual(voice_field["default_value"], "nova")

        # When file upload is explicitly exposed, "custom" option is preserved.
        exposed = parse_exposed_file_policies({"voice_file": "object"})
        filtered_open = filter_voice_settings_config(raw_grids, exposed_files=exposed)
        voice_field_open = filtered_open[0]["fields"][0]
        self.assertEqual([o["value"] for o in voice_field_open["select_options"]], ["nova", "custom"])
        self.assertEqual(voice_field_open["default_value"], "custom")

    def test_per_alias_dynamic_voice_settings_without_manual_option_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            plugins_dir = Path(tmpdir) / "plugins"
            plugins_dir.mkdir()
            _write_dynamic_voice_plugin(plugins_dir)

            host = PluginHost(
                plugins_dir=str(plugins_dir),
                settings={
                    "defaults": {"tts": "dyn-en"},
                    "plugins": {
                        "dyn-en": {
                            "guid": "77777777-7777-7777-7777-777777777777",
                            "concurrency": 1,
                            "settings": {"language_bundle": "en"},
                        },
                        "dyn-edie": {
                            "guid": "77777777-7777-7777-7777-777777777777",
                            "concurrency": 1,
                            "settings": {"language_bundle": "edie"},
                        },
                    },
                },
            )
            host.load()

            en_prov = host.get_provider_by_plugin("tts", "dyn-en")
            edie_prov = host.get_provider_by_plugin("tts", "dyn-edie")

            en_opts = [o["value"] for o in en_prov.filtered_voice_settings_config[0]["fields"][0]["select_options"]]
            edie_opts = [o["value"] for o in edie_prov.filtered_voice_settings_config[0]["fields"][0]["select_options"]]
            self.assertEqual(en_opts, ["nova", "selfie", "edie"])
            self.assertEqual(edie_opts, ["edie"])

            # Requesting "nova" on dyn-edie is rejected (422) without needing voice_settings.options in config
            with self.assertRaises(VoiceSettingsValidationError):
                resolve_effective_voice_settings(
                    raw_grids=edie_prov.raw_voice_settings_config,
                    filtered_grids=edie_prov.filtered_voice_settings_config,
                    plugin_settings=edie_prov.plugin_settings,
                    provider_defaults={},
                    request_voice_settings={"voice": "nova"},
                    blocked_keys=edie_prov.blocked_voice_settings,
                    allowed_keys=edie_prov.allowed_voice_settings,
                    exposed_files=edie_prov.exposed_file_policies,
                )

            resolved = resolve_effective_voice_settings(
                raw_grids=edie_prov.raw_voice_settings_config,
                filtered_grids=edie_prov.filtered_voice_settings_config,
                plugin_settings=edie_prov.plugin_settings,
                provider_defaults={},
                request_voice_settings={"voice": "edie"},
                blocked_keys=edie_prov.blocked_voice_settings,
                allowed_keys=edie_prov.allowed_voice_settings,
                exposed_files=edie_prov.exposed_file_policies,
            )
            self.assertEqual(resolved["voice"], "edie")


if __name__ == "__main__":
    unittest.main()
