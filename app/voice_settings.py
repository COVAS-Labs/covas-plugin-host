from __future__ import annotations

import json
import math
from copy import deepcopy
from typing import Any, Iterable

from lib.PluginSettingDefinitions import (
    SettingsElement,
    SettingsField,
    SettingsGrid,
    resolve_voice_settings,
    settings_fields,
)


# Fields that accept local filesystem paths are blocked by default on remote HTTP
# requests until a dedicated file-upload setting type is introduced.
DEFAULT_BLOCKED_VOICE_SETTINGS: frozenset[str] = frozenset(
    {
        "voice_file",
        "reference_audio_path",
    }
)

_NON_INPUT_FIELD_TYPES: frozenset[str] = frozenset({"paragraph", "notification", "error"})
_REMOTE_STRIPPED_FIELD_TYPES: frozenset[str] = frozenset({"button"})


class VoiceSettingsValidationError(ValueError):
    """Raised when incoming client voice_settings fail schema or policy validation."""


def _filter_elements(
    elements: list[SettingsElement],
    *,
    blocked_keys: frozenset[str],
    allowed_keys: frozenset[str] | None,
) -> list[SettingsElement]:
    filtered: list[SettingsElement] = []
    for element in elements:
        elem_type = element.get("type")
        key = str(element.get("key") or "")
        if elem_type == "condition":
            cond = element.get("condition") or {}
            cond_key = str(cond.get("key") or "")
            if cond_key in blocked_keys:
                continue
            nested = _filter_elements(
                list(element.get("fields") or []),  # type: ignore[arg-type]
                blocked_keys=blocked_keys,
                allowed_keys=allowed_keys,
            )
            if nested:
                copied = deepcopy(element)
                copied["fields"] = nested  # type: ignore[typeddict-unknown-key]
                filtered.append(copied)
            continue

        if elem_type in _REMOTE_STRIPPED_FIELD_TYPES:
            continue
        if key in blocked_keys:
            continue
        if elem_type not in _NON_INPUT_FIELD_TYPES and allowed_keys is not None and key not in allowed_keys:
            continue
        filtered.append(deepcopy(element))
    return filtered


def filter_voice_settings_config(
    grids: list[SettingsGrid] | None,
    *,
    blocked_keys: Iterable[str] = DEFAULT_BLOCKED_VOICE_SETTINGS,
    allowed_keys: Iterable[str] | None = None,
) -> list[SettingsGrid]:
    """Return a sanitized copy of a provider's voice_settings_config for remote exposure."""
    if not grids:
        return []
    blocked = frozenset(str(k) for k in blocked_keys)
    allowed = frozenset(str(k) for k in allowed_keys) if allowed_keys is not None else None
    result: list[SettingsGrid] = []
    for grid in grids:
        fields = _filter_elements(
            list(grid.get("fields") or []),
            blocked_keys=blocked,
            allowed_keys=allowed,
        )
        if not fields:
            continue
        copied = deepcopy(grid)
        copied["fields"] = fields
        result.append(copied)
    return result


def editable_voice_fields(grids: list[SettingsGrid]) -> dict[str, SettingsField]:
    """Return a mapping of editable voice setting keys to their field definitions."""
    fields: dict[str, SettingsField] = {}
    for grid in grids:
        for field in settings_fields(grid.get("fields", [])):
            field_type = field.get("type")
            if field_type in _NON_INPUT_FIELD_TYPES or field_type in _REMOTE_STRIPPED_FIELD_TYPES:
                continue
            key = field.get("key")
            if isinstance(key, str) and key:
                fields[key] = field
    return fields


def _validate_single_field(key: str, value: Any, field: SettingsField) -> Any:
    field_type = field.get("type")

    if field.get("readonly"):
        raise VoiceSettingsValidationError(f"Voice setting '{key}' is read-only")

    if field_type in ("text", "textarea"):
        if not isinstance(value, str):
            raise VoiceSettingsValidationError(f"Voice setting '{key}' must be a string")
        min_len = field.get("min_length")  # type: ignore[union-attr]
        max_len = field.get("max_length")  # type: ignore[union-attr]
        if isinstance(min_len, int) and len(value) < min_len:
            raise VoiceSettingsValidationError(f"Voice setting '{key}' must be at least {min_len} characters")
        if isinstance(max_len, int) and len(value) > max_len:
            raise VoiceSettingsValidationError(f"Voice setting '{key}' must be at most {max_len} characters")
        return value

    if field_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise VoiceSettingsValidationError(f"Voice setting '{key}' must be a number")
        num = float(value)
        if not math.isfinite(num):
            raise VoiceSettingsValidationError(f"Voice setting '{key}' must be a finite number")
        min_val = field.get("min_value")  # type: ignore[union-attr]
        max_val = field.get("max_value")  # type: ignore[union-attr]
        if isinstance(min_val, (int, float)) and num < float(min_val):
            raise VoiceSettingsValidationError(f"Voice setting '{key}' must be >= {min_val}")
        if isinstance(max_val, (int, float)) and num > float(max_val):
            raise VoiceSettingsValidationError(f"Voice setting '{key}' must be <= {max_val}")
        return value

    if field_type == "toggle":
        if not isinstance(value, bool):
            raise VoiceSettingsValidationError(f"Voice setting '{key}' must be a boolean")
        return value

    if field_type == "select":
        options = field.get("select_options") or []  # type: ignore[union-attr]
        valid_values = [opt.get("value") for opt in options if not opt.get("disabled", False)]
        allows_custom = bool(
            field.get("custom_value_label") or field.get("custom_search_callback")  # type: ignore[union-attr]
        )
        multi = bool(field.get("multi_select", False))  # type: ignore[union-attr]
        if multi:
            if not isinstance(value, list):
                raise VoiceSettingsValidationError(f"Voice setting '{key}' must be a list")
            for item in value:
                if valid_values and not allows_custom and item not in valid_values:
                    raise VoiceSettingsValidationError(f"Invalid option {item!r} for voice setting '{key}'")
            return value
        if valid_values and not allows_custom and value not in valid_values:
            raise VoiceSettingsValidationError(f"Invalid option {value!r} for voice setting '{key}'")
        if allows_custom and not isinstance(value, (str, int, float, bool)):
            raise VoiceSettingsValidationError(f"Voice setting '{key}' must be a scalar value")
        return value

    if field_type == "search_select":
        multi = bool(field.get("multi_select", False))  # type: ignore[union-attr]
        if multi:
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise VoiceSettingsValidationError(f"Voice setting '{key}' must be a list of strings")
            return value
        if not isinstance(value, str):
            raise VoiceSettingsValidationError(f"Voice setting '{key}' must be a string")
        return value

    if field_type == "json":
        if isinstance(value, dict):
            return json.dumps(value)
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except ValueError as exc:
                raise VoiceSettingsValidationError(f"Voice setting '{key}' must be valid JSON") from exc
            if not isinstance(parsed, dict):
                raise VoiceSettingsValidationError(f"Voice setting '{key}' must be a JSON object")
            return value
        raise VoiceSettingsValidationError(f"Voice setting '{key}' must be a JSON object or string")

    return value


def validate_voice_settings(
    incoming: Any,
    filtered_grids: list[SettingsGrid],
    *,
    blocked_keys: Iterable[str] = DEFAULT_BLOCKED_VOICE_SETTINGS,
    allowed_keys: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Validate client-supplied voice_settings against the exposed schema & policy."""
    if incoming is None:
        return {}
    if not isinstance(incoming, dict):
        raise VoiceSettingsValidationError("voice_settings must be a JSON object")

    blocked = frozenset(str(k) for k in blocked_keys)
    allowed = frozenset(str(k) for k in allowed_keys) if allowed_keys is not None else None
    fields = editable_voice_fields(filtered_grids)
    validated: dict[str, Any] = {}

    for raw_key, value in incoming.items():
        if not isinstance(raw_key, str) or not raw_key:
            raise VoiceSettingsValidationError("voice_settings keys must be non-empty strings")
        if raw_key in blocked:
            raise VoiceSettingsValidationError(f"Voice setting '{raw_key}' is not allowed on remote requests")
        if allowed is not None and raw_key not in allowed:
            raise VoiceSettingsValidationError(f"Voice setting '{raw_key}' is not allowed on remote requests")
        if value is None:
            continue

        if raw_key in fields:
            validated[raw_key] = _validate_single_field(raw_key, value, fields[raw_key])
        elif not fields and raw_key == "voice":
            # Legacy TTS plugins without voice_settings_config still accept `voice`.
            if not isinstance(value, str):
                raise VoiceSettingsValidationError("Voice setting 'voice' must be a string")
            validated["voice"] = value
        else:
            raise VoiceSettingsValidationError(f"Unknown voice setting '{raw_key}'")

    return validated


def resolve_effective_voice_settings(
    *,
    raw_grids: list[SettingsGrid] | None,
    filtered_grids: list[SettingsGrid],
    plugin_settings: dict[str, Any],
    provider_defaults: dict[str, Any],
    request_voice_settings: dict[str, Any] | None,
    explicit_voice: str | None = None,
    blocked_keys: Iterable[str] = DEFAULT_BLOCKED_VOICE_SETTINGS,
    allowed_keys: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Validate and merge voice settings using COVAS:NEXT precedence rules."""
    validated_request = validate_voice_settings(
        request_voice_settings,
        filtered_grids,
        blocked_keys=blocked_keys,
        allowed_keys=allowed_keys,
    )
    if explicit_voice is not None and "voice" not in validated_request:
        validated_explicit = validate_voice_settings(
            {"voice": explicit_voice},
            filtered_grids,
            blocked_keys=blocked_keys,
            allowed_keys=allowed_keys,
        )
        validated_request.update(validated_explicit)

    base_globals = {
        **{k: v for k, v in plugin_settings.items() if v is not None},
        **{k: v for k, v in provider_defaults.items() if v is not None},
    }
    return resolve_voice_settings(filtered_grids, base_globals, validated_request)


def voice_settings_json_schema(filtered_grids: list[SettingsGrid]) -> dict[str, Any]:
    """Generate a standard JSON Schema object from sanitized voice_settings_config."""
    fields = editable_voice_fields(filtered_grids)
    properties: dict[str, Any] = {}

    if not fields:
        properties["voice"] = {"type": "string", "title": "Voice"}
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": properties,
        }

    for key, field in fields.items():
        field_type = field.get("type")
        prop: dict[str, Any] = {}
        if field.get("label"):
            prop["title"] = field["label"]
        if "default_value" in field and field.get("default_value") is not None:
            prop["default"] = field["default_value"]

        if field_type in ("text", "textarea"):
            prop["type"] = "string"
            if isinstance(field.get("min_length"), int):  # type: ignore[union-attr]
                prop["minLength"] = field["min_length"]  # type: ignore[typeddict-item]
            if isinstance(field.get("max_length"), int):  # type: ignore[union-attr]
                prop["maxLength"] = field["max_length"]  # type: ignore[typeddict-item]
        elif field_type == "number":
            prop["type"] = "number"
            if isinstance(field.get("min_value"), (int, float)):  # type: ignore[union-attr]
                prop["minimum"] = field["min_value"]  # type: ignore[typeddict-item]
            if isinstance(field.get("max_value"), (int, float)):  # type: ignore[union-attr]
                prop["maximum"] = field["max_value"]  # type: ignore[typeddict-item]
        elif field_type == "toggle":
            prop["type"] = "boolean"
        elif field_type == "select":
            options = field.get("select_options") or []  # type: ignore[union-attr]
            values = [opt.get("value") for opt in options if not opt.get("disabled", False)]
            allows_custom = bool(
                field.get("custom_value_label") or field.get("custom_search_callback")  # type: ignore[union-attr]
            )
            multi = bool(field.get("multi_select", False))  # type: ignore[union-attr]
            item_schema: dict[str, Any] = {"type": "string"}
            if values and not allows_custom:
                item_schema = {"enum": values}
            if multi:
                prop["type"] = "array"
                prop["items"] = item_schema
            else:
                prop.update(item_schema)
        elif field_type == "search_select":
            multi = bool(field.get("multi_select", False))  # type: ignore[union-attr]
            prop = {**prop, **({"type": "array", "items": {"type": "string"}} if multi else {"type": "string"})}
        elif field_type == "json":
            prop["type"] = ["object", "string"]

        properties[key] = prop

    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
    }
