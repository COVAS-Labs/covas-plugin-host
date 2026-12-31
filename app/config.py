from __future__ import annotations

import json
import math
import os
from copy import deepcopy
from pathlib import Path
from typing import Any


DEFAULT_SETTINGS: dict[str, Any] = {
    "plugins_dir": "/app/plugins",
    "max_concurrent_requests": None,
    "max_stt_audio_sec": 60.0,
    "defaults": {},
    "plugins": {},
    "blocked_voice_settings": [],
    "stt": {},
    "tts": {},
    "embedding": {},
    "plugin_settings": {},
    "auth": {
        "jwt_secret": "",
        "jwt_algorithms": ["HS256"],
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _load_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Settings file must contain a JSON object: {path}")
    return data


def _validate_max_stt_audio_sec(value: Any, *, source: str = "max_stt_audio_sec") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{source} must be a non-negative finite number: {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{source} must be a non-negative finite number: {value!r}")
    return numeric


def resolve_settings_file(default_settings_file: str | Path | None = None) -> Path:
    env_settings_file = os.getenv("COVAS_SETTINGS_FILE")
    if env_settings_file:
        return Path(env_settings_file)
    if default_settings_file is not None:
        return Path(default_settings_file)
    return Path("/app/settings.json")


def load_settings(
    *,
    default_settings_file: str | Path | None = None,
    default_plugins_dir: str | Path | None = None,
) -> dict[str, Any]:
    settings = deepcopy(DEFAULT_SETTINGS)
    if default_plugins_dir is not None:
        settings["plugins_dir"] = str(default_plugins_dir)

    settings_file = resolve_settings_file(default_settings_file)
    file_settings = _load_json_file(settings_file)
    settings = _deep_merge(settings, file_settings)

    raw_max_stt = os.getenv("STT_MAX_AUDIO_SEC")
    if "max_stt_audio_sec" not in file_settings and raw_max_stt is not None and raw_max_stt.strip():
        raw_trimmed = raw_max_stt.strip()
        try:
            parsed_max_stt = float(raw_trimmed)
        except ValueError as exc:
            raise ValueError(
                f"STT_MAX_AUDIO_SEC must be a non-negative finite number: {raw_max_stt!r}"
            ) from exc
        settings["max_stt_audio_sec"] = _validate_max_stt_audio_sec(parsed_max_stt, source="STT_MAX_AUDIO_SEC")
    else:
        settings["max_stt_audio_sec"] = _validate_max_stt_audio_sec(settings.get("max_stt_audio_sec"))

    if os.getenv("COVAS_PLUGINS_DIR"):
        settings["plugins_dir"] = os.environ["COVAS_PLUGINS_DIR"]
    if os.getenv("COVAS_MAX_CONCURRENT_REQUESTS"):
        raw_max = os.environ["COVAS_MAX_CONCURRENT_REQUESTS"].strip()
        try:
            settings["max_concurrent_requests"] = int(raw_max)
        except ValueError as exc:
            raise ValueError(f"COVAS_MAX_CONCURRENT_REQUESTS must be an integer: {raw_max!r}") from exc
    if os.getenv("COVAS_STT_PROVIDER"):
        settings.setdefault("stt", {})["provider"] = os.environ["COVAS_STT_PROVIDER"]
    if os.getenv("COVAS_TTS_PROVIDER"):
        settings.setdefault("tts", {})["provider"] = os.environ["COVAS_TTS_PROVIDER"]
    if os.getenv("COVAS_TTS_VOICE"):
        settings.setdefault("tts", {})["voice"] = os.environ["COVAS_TTS_VOICE"]
    if os.getenv("COVAS_TTS_RESPONSE_FORMAT"):
        settings.setdefault("tts", {})["response_format"] = os.environ["COVAS_TTS_RESPONSE_FORMAT"]
    if os.getenv("COVAS_EMBEDDING_PROVIDER"):
        settings.setdefault("embedding", {})["provider"] = os.environ["COVAS_EMBEDDING_PROVIDER"]
    if os.getenv("COVAS_JWT_SECRET"):
        settings.setdefault("auth", {})["jwt_secret"] = os.environ["COVAS_JWT_SECRET"]

    plugin_settings_json = os.getenv("COVAS_PLUGIN_SETTINGS_JSON")
    if plugin_settings_json:
        parsed = json.loads(plugin_settings_json)
        if not isinstance(parsed, dict):
            raise ValueError("COVAS_PLUGIN_SETTINGS_JSON must be a JSON object")
        settings["plugin_settings"] = _deep_merge(settings.get("plugin_settings", {}), parsed)

    return settings
