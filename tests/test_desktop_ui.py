from __future__ import annotations

import json
import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from app.config import load_settings
from app.desktop import (
    HostControllerState,
    HostServerController,
    ensure_desktop_paths,
    format_listening_url,
    open_folder,
    resolve_desktop_paths,
)
from app.ui import format_applied_config_json, format_plugin_rows, parse_args


def _write_demo_tts_plugin(plugins_dir: Path, folder_name: str = "demo-tts") -> Path:
    plugin_dir = plugins_dir / folder_name
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "manifest.json").write_text(
        json.dumps(
            {
                "guid": "demo-tts-guid-1234",
                "name": "Demo TTS Plugin",
                "author": "Test",
                "version": "1.2.3",
                "repository": "",
                "description": "Demo TTS plugin for desktop UI tests",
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


            class DemoTTS(TTSModel):
                def __init__(self):
                    super().__init__(model_name="demo-tts", provider_name="demo-tts")

                def synthesize(self, text: str, voice: str):
                    yield b"\\x00\\x00" * 16


            class DemoPlugin(PluginBase):
                model_providers = [
                    {
                        "kind": "tts",
                        "id": "demo-tts",
                        "label": "Demo TTS",
                    }
                ]

                def __init__(self, plugin_manifest):
                    super().__init__(plugin_manifest)

                def create_model(self, provider_id: str, settings: dict):
                    if provider_id == "demo-tts":
                        return DemoTTS()
                    raise ValueError(provider_id)
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    return plugin_dir


class DesktopHelpersTests(unittest.TestCase):
    def test_format_listening_url(self) -> None:
        self.assertEqual(format_listening_url("127.0.0.1", 8000), "http://127.0.0.1:8000")
        self.assertEqual(format_listening_url("0.0.0.0", 8000), "http://127.0.0.1:8000")
        self.assertEqual(format_listening_url("::", 8123), "http://[::1]:8123")
        self.assertEqual(format_listening_url("localhost", 9000), "http://localhost:9000")

    def test_resolve_and_ensure_desktop_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "appdata"
            with patch.dict(os.environ, {}, clear=True):
                paths = resolve_desktop_paths(data_dir=data_dir)
            self.assertEqual(paths.settings_file, data_dir / "settings.json")
            self.assertEqual(paths.plugins_dir, data_dir / "plugins")

            ensure_desktop_paths(paths)
            self.assertTrue(paths.plugins_dir.is_dir())
            self.assertEqual(json.loads(paths.settings_file.read_text(encoding="utf-8")), {})

            # Existing settings.json must not be overwritten.
            paths.settings_file.write_text('{"max_concurrent_requests": 4}\n', encoding="utf-8")
            ensure_desktop_paths(paths)
            self.assertEqual(
                json.loads(paths.settings_file.read_text(encoding="utf-8")),
                {"max_concurrent_requests": 4},
            )

    def test_load_settings_desktop_defaults_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            default_settings = base / "settings.json"
            default_plugins = base / "plugins"
            custom_plugins = base / "custom-plugins"

            default_settings.write_text("{}", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                cfg = load_settings(
                    default_settings_file=default_settings,
                    default_plugins_dir=default_plugins,
                )
            self.assertEqual(cfg["plugins_dir"], str(default_plugins))

            # settings.json plugins_dir overrides desktop default
            default_settings.write_text(
                json.dumps({"plugins_dir": str(custom_plugins)}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                cfg = load_settings(
                    default_settings_file=default_settings,
                    default_plugins_dir=default_plugins,
                )
            self.assertEqual(cfg["plugins_dir"], str(custom_plugins))

            # COVAS_PLUGINS_DIR overrides settings.json
            env_plugins = base / "env-plugins"
            with patch.dict(os.environ, {"COVAS_PLUGINS_DIR": str(env_plugins)}, clear=True):
                cfg = load_settings(
                    default_settings_file=default_settings,
                    default_plugins_dir=default_plugins,
                )
            self.assertEqual(cfg["plugins_dir"], str(env_plugins))

    def test_open_folder_creates_and_dispatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "new-folder"
            with patch("app.desktop.sys.platform", "darwin"), patch("app.desktop.subprocess.Popen") as popen:
                resolved = open_folder(target)
            self.assertTrue(target.is_dir())
            self.assertEqual(resolved, target.resolve())
            popen.assert_called_once_with(["open", str(target.resolve())])

            with patch("app.desktop.sys.platform", "linux"), patch("app.desktop.subprocess.Popen") as popen:
                open_folder(target)
            popen.assert_called_once_with(["xdg-open", str(target.resolve())])

    def test_ui_formatting_and_args(self) -> None:
        args = parse_args(["--headless", "--host", "0.0.0.0", "--port", "9123"])
        self.assertTrue(args.headless)
        self.assertEqual(args.host, "0.0.0.0")
        self.assertEqual(args.port, 9123)

        state = HostControllerState(
            state="running",
            config={"plugins_dir": "/tmp/plugins", "tts": {"provider": "demo-tts"}},
            plugins=[
                {
                    "slug": "demo-tts",
                    "name": "Demo TTS",
                    "version": "1.0.0",
                    "guid": "guid-1",
                    "folder": "/tmp/plugins/demo-tts",
                    "registered_providers": [{"id": "demo-tts", "kind": "tts", "label": "Demo"}],
                    "active_providers": [
                        {"id": "demo-tts/demo-tts", "kind": "tts", "concurrency": 2}
                    ],
                },
                {
                    "slug": "idle-plugin",
                    "name": "Idle Plugin",
                    "version": "0.1.0",
                    "guid": "guid-2",
                    "folder": "/tmp/plugins/idle-plugin",
                    "registered_providers": [{"id": "idle-stt", "kind": "stt", "label": "Idle"}],
                    "active_providers": [],
                },
            ],
            failed_plugins=[
                {
                    "file": "/tmp/plugins/broken/manifest.json",
                    "manifest": {"name": "Broken Plugin", "version": "0.0.1"},
                    "error": "ModuleNotFoundError: nope",
                }
            ],
        )
        rows = format_plugin_rows(state)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["status"], "Loaded (Active)")
        self.assertIn("tts: demo-tts/demo-tts (x2)", rows[0]["providers"])
        self.assertEqual(rows[1]["status"], "Loaded")
        self.assertIn("Registered (not enabled)", rows[1]["providers"])
        self.assertEqual(rows[2]["status"], "Failed")
        self.assertIn("ModuleNotFoundError", rows[2]["providers"])

        formatted = format_applied_config_json(state.config)
        self.assertEqual(json.loads(formatted), state.config)


class HostServerControllerIntegrationTests(unittest.TestCase):
    def test_start_restart_reloads_plugins_and_recovers_from_bad_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "host-data"
            controller = HostServerController(
                host="127.0.0.1",
                port=0,
                data_dir=data_dir,
            )
            try:
                controller.start()
                initial = controller.wait_until_ready(timeout=15.0)
                self.assertEqual(initial.state, "running", f"Unexpected state: {initial}")
                self.assertTrue(initial.listening_url.startswith("http://127.0.0.1:"))
                self.assertNotEqual(initial.port, 0)
                self.assertEqual(initial.plugins, [])
                self.assertEqual(initial.plugins_dir, (data_dir / "plugins").resolve())
                self.assertEqual(initial.settings_file, (data_dir / "settings.json").resolve())

                resp = httpx.get(f"{initial.listening_url}/health", timeout=5.0)
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json()["status"], "ok")

                # Install a plugin and update settings.json, then restart.
                _write_demo_tts_plugin(data_dir / "plugins")
                (data_dir / "settings.json").write_text(
                    json.dumps(
                        {
                            "tts": {"provider": "demo-tts", "voice": "default"},
                            "max_concurrent_requests": 4,
                        }
                    ),
                    encoding="utf-8",
                )

                controller.restart()
                reloaded = controller.wait_until_ready(timeout=15.0)
                self.assertEqual(reloaded.state, "running", f"Unexpected state: {reloaded}")
                self.assertEqual(len(reloaded.plugins), 1)
                self.assertEqual(reloaded.plugins[0]["name"], "Demo TTS Plugin")
                self.assertEqual(len(reloaded.loaded_providers), 1)
                self.assertEqual(reloaded.loaded_providers[0]["id"], "demo-tts/demo-tts")
                self.assertTrue(reloaded.readiness["tts"])
                self.assertEqual(reloaded.config["max_concurrent_requests"], 4)
                self.assertEqual(reloaded.config["tts"]["provider"], "demo-tts")

                resp2 = httpx.get(f"{reloaded.listening_url}/health", timeout=5.0)
                self.assertEqual(resp2.status_code, 200)
                health_json = resp2.json()
                self.assertTrue(health_json["tts_ready"])
                self.assertEqual(len(health_json["plugins"]), 1)

                # Corrupt settings.json -> restart should cleanly surface an error state.
                (data_dir / "settings.json").write_text("{not valid json", encoding="utf-8")
                controller.restart()
                broken = controller.wait_until_ready(timeout=15.0)
                self.assertEqual(broken.state, "error")
                self.assertTrue(broken.error)

                # Fix settings.json -> restart should recover cleanly.
                (data_dir / "settings.json").write_text("{}\n", encoding="utf-8")
                controller.restart()
                recovered = controller.wait_until_ready(timeout=15.0)
                self.assertEqual(recovered.state, "running", f"Unexpected state: {recovered}")
                self.assertIsNone(recovered.error)
                self.assertEqual(len(recovered.plugins), 1)
            finally:
                controller.stop()


if __name__ == "__main__":
    unittest.main()
