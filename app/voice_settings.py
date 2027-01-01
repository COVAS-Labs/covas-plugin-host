from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from typing import Any, Iterable, Literal
from urllib.parse import unquote

from lib.PluginSettingDefinitions import (
    FileValidationError,
    PluginFile,
    SettingsElement,
    SettingsField,
    SettingsGrid,
    hydrate_file_settings,
    resolve_voice_settings,
    settings_fields,
    validate_file_constraints,
)


# Legacy text fields that accept local filesystem paths remain blocked by default
# on remote HTTP requests. Dedicated `type: "file"` fields are ALWAYS blocked by
# default unless explicitly opted in via `voice_settings.files`.
DEFAULT_BLOCKED_VOICE_SETTINGS: frozenset[str] = frozenset(
    {
        "voice_file",
        "reference_audio_path",
    }
)

FileApiFormat = Literal["object", "base64", "data_url", "multipart"]
SUPPORTED_FILE_API_FORMATS: tuple[FileApiFormat, ...] = ("object", "base64", "data_url", "multipart")
DEFAULT_MAX_REMOTE_FILE_BYTES: int = 10 * 1024 * 1024  # 10 MiB safety cap

_NON_INPUT_FIELD_TYPES: frozenset[str] = frozenset({"paragraph", "notification", "error"})
_REMOTE_STRIPPED_FIELD_TYPES: frozenset[str] = frozenset({"button"})


class VoiceSettingsValidationError(ValueError):
    """Raised when incoming client voice_settings fail schema or policy validation."""


@dataclass(frozen=True)
class ExposedFilePolicy:
    """Host-configured opt-in policy for exposing one `file` setting over HTTP."""

    formats: tuple[FileApiFormat, ...] = ("object",)
    max_size_bytes: int | None = None
    min_size_bytes: int | None = None
    allowed_extensions: tuple[str, ...] | None = None
    allowed_mime_types: tuple[str, ...] | None = None
    allowed_filenames: tuple[str, ...] | None = None
    filename_patterns: tuple[str, ...] | None = None

    @property
    def primary_format(self) -> FileApiFormat:
        return self.formats[0]


def _str_tuple(raw: Any) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        return (cleaned,) if cleaned else None
    if isinstance(raw, (list, tuple)):
        items = tuple(str(item).strip() for item in raw if isinstance(item, str) and item.strip())
        return items or None
    raise ValueError(f"Expected list of strings for file restriction, got {type(raw).__name__}")


def _optional_nonneg_int(raw: Any, label: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return raw


def parse_exposed_file_policies(raw_files_cfg: Any) -> dict[str, ExposedFilePolicy]:
    """Parse host opt-in file exposure config (`voice_settings.files` / `file_settings`)."""
    if not isinstance(raw_files_cfg, dict):
        return {}
    policies: dict[str, ExposedFilePolicy] = {}
    for key, raw in raw_files_cfg.items():
        if not isinstance(key, str) or not key.strip():
            continue
        if raw is False or raw is None:
            continue
        if isinstance(raw, str):
            fmt = raw.strip().lower()
            if fmt not in SUPPORTED_FILE_API_FORMATS:
                raise ValueError(
                    f"Unsupported file API format {raw!r} for '{key}' "
                    f"(supported: {', '.join(SUPPORTED_FILE_API_FORMATS)})"
                )
            policies[key] = ExposedFilePolicy(formats=(fmt,))  # type: ignore[arg-type]
            continue
        if not isinstance(raw, dict):
            raise ValueError(f"File policy for '{key}' must be an object or format name")
        if raw.get("enabled", True) is False:
            continue
        raw_formats = raw.get("formats")
        if raw_formats is None:
            single = raw.get("format", "object")
            raw_formats = [single]
        if isinstance(raw_formats, str):
            raw_formats = [raw_formats]
        if not isinstance(raw_formats, (list, tuple)) or not raw_formats:
            raise ValueError(f"File policy for '{key}' must specify at least one API format")
        parsed_formats: list[FileApiFormat] = []
        for item in raw_formats:
            fmt = str(item).strip().lower()
            if fmt not in SUPPORTED_FILE_API_FORMATS:
                raise ValueError(
                    f"Unsupported file API format {item!r} for '{key}' "
                    f"(supported: {', '.join(SUPPORTED_FILE_API_FORMATS)})"
                )
            if fmt not in parsed_formats:
                parsed_formats.append(fmt)  # type: ignore[arg-type]
        policies[key] = ExposedFilePolicy(
            formats=tuple(parsed_formats),
            max_size_bytes=_optional_nonneg_int(raw.get("max_size_bytes"), f"{key}.max_size_bytes"),
            min_size_bytes=_optional_nonneg_int(raw.get("min_size_bytes"), f"{key}.min_size_bytes"),
            allowed_extensions=_str_tuple(raw.get("allowed_extensions")),
            allowed_mime_types=_str_tuple(raw.get("allowed_mime_types")),
            allowed_filenames=_str_tuple(raw.get("allowed_filenames")),
            filename_patterns=_str_tuple(raw.get("filename_patterns")),
        )
    return policies


def _effective_max_size(field: dict[str, Any], policy: ExposedFilePolicy) -> int:
    candidates = [DEFAULT_MAX_REMOTE_FILE_BYTES]
    plugin_max = field.get("max_size_bytes")
    if isinstance(plugin_max, int) and plugin_max >= 0:
        candidates.append(plugin_max)
    if policy.max_size_bytes is not None:
        candidates.append(policy.max_size_bytes)
    return min(candidates)


def _effective_min_size(field: dict[str, Any], policy: ExposedFilePolicy) -> int | None:
    candidates: list[int] = []
    plugin_min = field.get("min_size_bytes")
    if isinstance(plugin_min, int) and plugin_min >= 0:
        candidates.append(plugin_min)
    if policy.min_size_bytes is not None:
        candidates.append(policy.min_size_bytes)
    return max(candidates) if candidates else None


def _intersect_casefold(first: Iterable[str] | None, second: Iterable[str] | None, *, dot_prefix: bool = False) -> list[str] | None:
    def norm(items: Iterable[str] | None) -> list[str] | None:
        if not items:
            return None
        out: list[str] = []
        for item in items:
            cleaned = str(item).strip().lower()
            if not cleaned:
                continue
            if dot_prefix and not cleaned.startswith("."):
                cleaned = f".{cleaned}"
            if cleaned not in out:
                out.append(cleaned)
        return out or None

    a = norm(first)
    b = norm(second)
    if a is None:
        return b
    if b is None:
        return a
    b_set = set(b)
    return [item for item in a if item in b_set]


def _merge_exposed_file_field(field: SettingsField, policy: ExposedFilePolicy) -> dict[str, Any]:
    """Produce the sanitized FileSetting advertised to remote clients in /api/v1/catalog."""
    merged = deepcopy(dict(field))
    # Never leak a server-local default file path over the catalog API.
    merged["default_value"] = None
    merged["api_format"] = policy.primary_format
    if len(policy.formats) > 1:
        merged["api_formats"] = list(policy.formats)

    merged["max_size_bytes"] = _effective_max_size(merged, policy)
    min_size = _effective_min_size(merged, policy)
    if min_size is not None:
        merged["min_size_bytes"] = min_size

    exts = _intersect_casefold(merged.get("allowed_extensions"), policy.allowed_extensions, dot_prefix=True)
    if exts is not None:
        merged["allowed_extensions"] = exts
    elif "allowed_extensions" in merged:
        merged["allowed_extensions"] = None

    names = _intersect_casefold(merged.get("allowed_filenames"), policy.allowed_filenames)
    if names is not None:
        merged["allowed_filenames"] = names

    if policy.allowed_mime_types is not None:
        # Advertise host MIME restrictions (validation still enforces both plugin and host MIME rules).
        merged["allowed_mime_types"] = list(policy.allowed_mime_types)
    if policy.filename_patterns is not None:
        merged["filename_patterns"] = list(policy.filename_patterns)

    return merged


def _has_input_fields(elements: list[SettingsElement]) -> bool:
    for elem in elements:
        elem_type = elem.get("type")
        if elem_type == "condition":
            if _has_input_fields(list(elem.get("fields") or [])):  # type: ignore[arg-type]
                return True
        elif elem_type not in _NON_INPUT_FIELD_TYPES and elem_type not in _REMOTE_STRIPPED_FIELD_TYPES:
            return True
    return False


def _filter_elements(
    elements: list[SettingsElement],
    *,
    blocked_keys: frozenset[str],
    explicitly_denied: frozenset[str],
    allowed_keys: frozenset[str] | None,
    exposed_files: dict[str, ExposedFilePolicy],
    option_filters: dict[str, frozenset[Any]] | None = None,
    pruned_select_values: dict[str, set[Any]] | None = None,
    kept_select_values: dict[str, set[Any]] | None = None,
) -> list[SettingsElement]:
    filtered: list[SettingsElement] = []
    for element in elements:
        elem_type = element.get("type")
        key = str(element.get("key") or "")
        if elem_type == "condition":
            cond = element.get("condition") or {}
            cond_key = str(cond.get("key") or "")
            cond_op = str(cond.get("operator") or "")
            cond_val = cond.get("value")
            if cond_key in blocked_keys and cond_key not in exposed_files:
                continue
            raw_nested = list(element.get("fields") or [])  # type: ignore[arg-type]
            nested = _filter_elements(
                raw_nested,
                blocked_keys=blocked_keys,
                explicitly_denied=explicitly_denied,
                allowed_keys=allowed_keys,
                exposed_files=exposed_files,
                option_filters=option_filters,
                pruned_select_values=pruned_select_values,
                kept_select_values=kept_select_values,
            )
            if nested:
                if cond_op == "eq" and cond_key and cond_val is not None and kept_select_values is not None:
                    kept_select_values.setdefault(cond_key, set()).add(cond_val)
                copied = deepcopy(element)
                copied["fields"] = nested  # type: ignore[typeddict-unknown-key]
                filtered.append(copied)
            elif (
                cond_op == "eq"
                and cond_key
                and cond_val is not None
                and pruned_select_values is not None
                and _has_input_fields(raw_nested)
            ):
                # All gated input/file fields under this `key == value` condition were stripped
                # (e.g. a blocked FileSetting like `voice_file` under `voice == "custom"`), so
                # remember to prune that now-dead option from the select dropdown.
                pruned_select_values.setdefault(cond_key, set()).add(cond_val)
            continue

        if elem_type in _REMOTE_STRIPPED_FIELD_TYPES:
            continue

        if elem_type == "file":
            # Block ALL `file` settings by default; require explicit opt-in via exposed_files.
            policy = exposed_files.get(key)
            if policy is None or key in explicitly_denied:
                continue
            if allowed_keys is not None and key not in allowed_keys:
                continue
            filtered.append(_merge_exposed_file_field(element, policy))  # type: ignore[arg-type]
            continue

        if key in blocked_keys:
            continue
        if elem_type not in _NON_INPUT_FIELD_TYPES and allowed_keys is not None and key not in allowed_keys:
            continue
        copied = deepcopy(element)
        if elem_type == "select" and option_filters and key in option_filters:
            allowed_vals = option_filters[key]
            opts = list(copied.get("select_options") or [])  # type: ignore[arg-type]
            filtered_opts = [opt for opt in opts if opt.get("value") in allowed_vals]
            copied["select_options"] = filtered_opts  # type: ignore[typeddict-unknown-key]
            if filtered_opts and copied.get("default_value") not in allowed_vals:
                copied["default_value"] = filtered_opts[0].get("value")  # type: ignore[typeddict-unknown-key]
        filtered.append(copied)
    return filtered


def _prune_dead_select_options(
    elements: list[SettingsElement],
    dead_values_by_key: dict[str, set[Any]],
) -> None:
    if not dead_values_by_key:
        return
    for element in elements:
        elem_type = element.get("type")
        if elem_type == "condition":
            _prune_dead_select_options(
                list(element.get("fields") or []),  # type: ignore[arg-type]
                dead_values_by_key,
            )
            continue
        if elem_type != "select":
            continue
        key = str(element.get("key") or "")
        dead_vals = dead_values_by_key.get(key)
        if not dead_vals:
            continue
        opts = list(element.get("select_options") or [])  # type: ignore[arg-type]
        remaining = [opt for opt in opts if opt.get("value") not in dead_vals]
        element["select_options"] = remaining  # type: ignore[typeddict-unknown-key]
        if remaining and element.get("default_value") in dead_vals:
            element["default_value"] = remaining[0].get("value")  # type: ignore[typeddict-unknown-key]


def filter_voice_settings_config(
    grids: list[SettingsGrid] | None,
    *,
    blocked_keys: Iterable[str] = DEFAULT_BLOCKED_VOICE_SETTINGS,
    explicitly_denied: Iterable[str] = (),
    allowed_keys: Iterable[str] | None = None,
    exposed_files: dict[str, ExposedFilePolicy] | None = None,
    option_filters: dict[str, Iterable[Any]] | None = None,
) -> list[SettingsGrid]:
    """Return a sanitized copy of a provider's voice_settings_config for remote exposure."""
    if not grids:
        return []
    blocked = frozenset(str(k) for k in blocked_keys)
    denied = frozenset(str(k) for k in explicitly_denied)
    allowed = frozenset(str(k) for k in allowed_keys) if allowed_keys is not None else None
    file_policies = dict(exposed_files or {})
    normalized_opt_filters = (
        {str(k): frozenset(v) for k, v in option_filters.items() if isinstance(v, (list, tuple, set, frozenset))}
        if isinstance(option_filters, dict)
        else None
    )
    pruned_select_values: dict[str, set[Any]] = {}
    kept_select_values: dict[str, set[Any]] = {}
    result: list[SettingsGrid] = []
    for grid in grids:
        fields = _filter_elements(
            list(grid.get("fields") or []),
            blocked_keys=blocked,
            explicitly_denied=denied,
            allowed_keys=allowed,
            exposed_files=file_policies,
            option_filters=normalized_opt_filters,
            pruned_select_values=pruned_select_values,
            kept_select_values=kept_select_values,
        )
        if not fields:
            continue
        copied = deepcopy(grid)
        copied["fields"] = fields
        result.append(copied)

    dead_values_by_key: dict[str, set[Any]] = {}
    for key, pruned_vals in pruned_select_values.items():
        still_used = kept_select_values.get(key, set())
        dead = pruned_vals - still_used
        if dead:
            dead_values_by_key[key] = dead
    if dead_values_by_key:
        for grid in result:
            _prune_dead_select_options(list(grid.get("fields") or []), dead_values_by_key)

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


def _decode_base64_bounded(raw_b64: str, max_bytes: int, key: str) -> bytes:
    cleaned = "".join(raw_b64.split())
    max_b64_len = ((max_bytes + 2) // 3) * 4
    if len(cleaned) > max_b64_len:
        raise VoiceSettingsValidationError(
            f"File setting '{key}' exceeds maximum size ({max_bytes} bytes)"
        )
    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except Exception as exc:
        raise VoiceSettingsValidationError(f"File setting '{key}' contains invalid base64 data") from exc
    if len(decoded) > max_bytes:
        raise VoiceSettingsValidationError(
            f"File setting '{key}' exceeds maximum size ({len(decoded)} bytes > {max_bytes} bytes)"
        )
    return decoded


def _default_filename_for_raw_base64(key: str, raw_field: dict[str, Any], policy: ExposedFilePolicy) -> str:
    exts = _intersect_casefold(raw_field.get("allowed_extensions"), policy.allowed_extensions, dot_prefix=True)
    if exts:
        return f"{key}{exts[0]}"
    return key


def _parse_remote_file_value(
    key: str,
    value: Any,
    raw_field: dict[str, Any],
    policy: ExposedFilePolicy,
) -> PluginFile:
    max_bytes = _effective_max_size(raw_field, policy)

    handle: PluginFile
    if isinstance(value, PluginFile):
        if "multipart" not in policy.formats:
            raise VoiceSettingsValidationError(
                f"File setting '{key}' does not allow multipart uploads (allowed: {', '.join(policy.formats)})"
            )
        handle = value
    elif isinstance(value, dict):
        if "object" not in policy.formats:
            raise VoiceSettingsValidationError(
                f"File setting '{key}' does not allow JSON object uploads (allowed: {', '.join(policy.formats)})"
            )
        raw_b64 = value.get("content_base64") if "content_base64" in value else value.get("data_base64")
        if not isinstance(raw_b64, str) or not raw_b64.strip():
            raise VoiceSettingsValidationError(
                f"File setting '{key}' object must include a non-empty 'content_base64' string"
            )
        if "path" in value:
            raise VoiceSettingsValidationError(
                f"File setting '{key}' must not specify a local filesystem 'path'"
            )
        decoded = _decode_base64_bounded(raw_b64, max_bytes, key)
        raw_name = value.get("filename") or value.get("name")
        filename = (
            str(raw_name).strip()
            if isinstance(raw_name, str) and raw_name.strip()
            else _default_filename_for_raw_base64(key, raw_field, policy)
        )
        raw_mime = value.get("mime_type")
        mime_type = str(raw_mime).strip() if isinstance(raw_mime, str) and raw_mime.strip() else None
        try:
            handle = PluginFile.from_bytes(decoded, name=filename, mime_type=mime_type)
        except FileValidationError as exc:
            raise VoiceSettingsValidationError(str(exc)) from exc
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise VoiceSettingsValidationError(f"File setting '{key}' must not be empty")
        if stripped.lower().startswith("data:"):
            if "data_url" not in policy.formats:
                raise VoiceSettingsValidationError(
                    f"File setting '{key}' does not allow data URL uploads (allowed: {', '.join(policy.formats)})"
                )
            comma_idx = stripped.find(",")
            if comma_idx < 0:
                raise VoiceSettingsValidationError(f"File setting '{key}' is not a valid data URL")
            header = stripped[5:comma_idx]
            payload_b64 = stripped[comma_idx + 1 :]
            parts = [part.strip() for part in header.split(";") if part.strip()]
            if not any(part.lower() == "base64" for part in parts):
                raise VoiceSettingsValidationError(f"File setting '{key}' data URL must be base64-encoded")
            mime_type: str | None = None
            filename: str | None = None
            for part in parts:
                lower = part.lower()
                if lower == "base64":
                    continue
                if lower.startswith("name="):
                    filename = unquote(part[5:].strip().strip('"'))
                elif "/" in part and mime_type is None:
                    mime_type = part
            decoded = _decode_base64_bounded(payload_b64, max_bytes, key)
            try:
                handle = PluginFile.from_bytes(
                    decoded,
                    name=filename or _default_filename_for_raw_base64(key, raw_field, policy),
                    mime_type=mime_type,
                )
            except FileValidationError as exc:
                raise VoiceSettingsValidationError(str(exc)) from exc
        else:
            if "base64" not in policy.formats:
                raise VoiceSettingsValidationError(
                    f"File setting '{key}' does not allow raw base64 strings (allowed: {', '.join(policy.formats)})"
                )
            decoded = _decode_base64_bounded(stripped, max_bytes, key)
            try:
                handle = PluginFile.from_bytes(
                    decoded,
                    name=_default_filename_for_raw_base64(key, raw_field, policy),
                )
            except FileValidationError as exc:
                raise VoiceSettingsValidationError(str(exc)) from exc
    else:
        raise VoiceSettingsValidationError(
            f"Unsupported payload type for file setting '{key}' (allowed formats: {', '.join(policy.formats)})"
        )

    # Enforce BOTH plugin restrictions and host policy restrictions (strictest intersection).
    try:
        validate_file_constraints(
            filename=handle.name,
            size=handle.size,
            mime_type=handle.mime_type,
            field=raw_field,
        )
        validate_file_constraints(
            filename=handle.name,
            size=handle.size,
            mime_type=handle.mime_type,
            min_size_bytes=policy.min_size_bytes,
            max_size_bytes=max_bytes,
            allowed_extensions=list(policy.allowed_extensions) if policy.allowed_extensions else None,
            allowed_mime_types=list(policy.allowed_mime_types) if policy.allowed_mime_types else None,
            allowed_filenames=list(policy.allowed_filenames) if policy.allowed_filenames else None,
            filename_patterns=list(policy.filename_patterns) if policy.filename_patterns else None,
        )
    except FileValidationError as exc:
        raise VoiceSettingsValidationError(str(exc)) from exc

    return handle


def _validate_single_field(
    key: str,
    value: Any,
    field: SettingsField,
    *,
    raw_field: SettingsField | None = None,
    file_policy: ExposedFilePolicy | None = None,
) -> Any:
    field_type = field.get("type")

    if field.get("readonly"):
        raise VoiceSettingsValidationError(f"Voice setting '{key}' is read-only")

    if field_type == "file":
        if file_policy is None:
            raise VoiceSettingsValidationError(f"File setting '{key}' is not allowed on remote requests")
        return _parse_remote_file_value(key, value, dict(raw_field or field), file_policy)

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
    raw_grids: list[SettingsGrid] | None = None,
    blocked_keys: Iterable[str] = DEFAULT_BLOCKED_VOICE_SETTINGS,
    explicitly_denied: Iterable[str] = (),
    allowed_keys: Iterable[str] | None = None,
    exposed_files: dict[str, ExposedFilePolicy] | None = None,
    uploaded_files: dict[str, PluginFile] | None = None,
) -> dict[str, Any]:
    """Validate client-supplied voice_settings against the exposed schema & policy."""
    if incoming is None:
        incoming = {}
    if not isinstance(incoming, dict):
        raise VoiceSettingsValidationError("voice_settings must be a JSON object")

    blocked = frozenset(str(k) for k in blocked_keys)
    denied = frozenset(str(k) for k in explicitly_denied)
    allowed = frozenset(str(k) for k in allowed_keys) if allowed_keys is not None else None
    file_policies = dict(exposed_files or {})
    fields = editable_voice_fields(filtered_grids)
    raw_fields = editable_voice_fields(raw_grids or [])
    validated: dict[str, Any] = {}

    combined: dict[str, Any] = dict(incoming)
    if uploaded_files:
        for file_key, file_handle in uploaded_files.items():
            combined[file_key] = file_handle

    for raw_key, value in combined.items():
        if not isinstance(raw_key, str) or not raw_key:
            raise VoiceSettingsValidationError("voice_settings keys must be non-empty strings")
        if raw_key in denied:
            raise VoiceSettingsValidationError(f"Voice setting '{raw_key}' is not allowed on remote requests")
        is_exposed_file = raw_key in file_policies and raw_key in fields and fields[raw_key].get("type") == "file"
        if raw_key in blocked and not is_exposed_file:
            raise VoiceSettingsValidationError(f"Voice setting '{raw_key}' is not allowed on remote requests")
        if allowed is not None and raw_key not in allowed:
            raise VoiceSettingsValidationError(f"Voice setting '{raw_key}' is not allowed on remote requests")
        if value is None:
            continue

        if raw_key in fields:
            validated[raw_key] = _validate_single_field(
                raw_key,
                value,
                fields[raw_key],
                raw_field=raw_fields.get(raw_key),
                file_policy=file_policies.get(raw_key),
            )
        elif raw_key in raw_fields and raw_fields[raw_key].get("type") == "file":
            raise VoiceSettingsValidationError(f"File setting '{raw_key}' is not allowed on remote requests")
        elif not fields and raw_key == "voice":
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
    explicitly_denied: Iterable[str] = (),
    allowed_keys: Iterable[str] | None = None,
    exposed_files: dict[str, ExposedFilePolicy] | None = None,
    uploaded_files: dict[str, PluginFile] | None = None,
) -> dict[str, Any]:
    """Validate and merge voice settings using COVAS:NEXT precedence rules."""
    validated_request = validate_voice_settings(
        request_voice_settings,
        filtered_grids,
        raw_grids=raw_grids,
        blocked_keys=blocked_keys,
        explicitly_denied=explicitly_denied,
        allowed_keys=allowed_keys,
        exposed_files=exposed_files,
        uploaded_files=uploaded_files,
    )
    if explicit_voice is not None and "voice" not in validated_request:
        validated_explicit = validate_voice_settings(
            {"voice": explicit_voice},
            filtered_grids,
            raw_grids=raw_grids,
            blocked_keys=blocked_keys,
            explicitly_denied=explicitly_denied,
            allowed_keys=allowed_keys,
            exposed_files=exposed_files,
        )
        validated_request.update(validated_explicit)

    base_globals = {
        **{k: v for k, v in plugin_settings.items() if v is not None},
        **{k: v for k, v in provider_defaults.items() if v is not None},
    }
    if raw_grids:
        # Hydrate server-local default files into PluginFile handles while keeping
        # remote-supplied values strictly validated through _parse_remote_file_value.
        base_globals = hydrate_file_settings(raw_grids, base_globals, strict=False)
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
        elif field_type == "file":
            api_fmt = field.get("api_format", "object")
            if api_fmt == "object":
                prop["type"] = "object"
                prop["required"] = ["content_base64"]
                prop["additionalProperties"] = False
                prop["properties"] = {
                    "filename": {"type": "string"},
                    "content_base64": {"type": "string", "contentEncoding": "base64"},
                    "mime_type": {"type": "string"},
                }
            elif api_fmt == "data_url":
                prop["type"] = "string"
                prop["pattern"] = "^data:[^,]*;base64,"
            elif api_fmt == "multipart":
                prop["type"] = "string"
                prop["format"] = "binary"
            else:
                prop["type"] = "string"
                prop["contentEncoding"] = "base64"
            for meta_key in (
                "api_format",
                "max_size_bytes",
                "min_size_bytes",
                "allowed_extensions",
                "allowed_mime_types",
                "allowed_filenames",
                "filename_patterns",
            ):
                if field.get(meta_key) is not None:
                    prop[f"x-{meta_key.replace('_', '-')}"] = field[meta_key]

        properties[key] = prop

    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
    }
