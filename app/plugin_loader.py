from __future__ import annotations

import asyncio
import heapq
import importlib
import json
import os
import queue
import re
import sys
import threading
import traceback
from collections import deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .concurrency import (
    OverloadedError,
    PRIORITY_RANK,
    Priority,
    PriorityConcurrencyLimiter,
)
from .stt_streaming import (
    STT_STREAM_CHANNELS,
    STT_STREAM_SAMPLE_RATE,
    STT_STREAM_SAMPLE_WIDTH,
    is_streaming_stt_model,
)
from .voice_settings import (
    DEFAULT_BLOCKED_VOICE_SETTINGS,
    ExposedFilePolicy,
    filter_voice_settings_config,
    parse_exposed_file_policies,
    voice_settings_json_schema,
)
from lib.Logger import log
from lib.Models import EmbeddingModel, STTModel, TTSModel
from lib.PluginBase import PluginBase, PluginManifest
from lib.PluginSettingDefinitions import (
    ModelProviderDefinition,
    SettingsGrid,
    hydrate_file_settings,
    settings_fields,
)


SUPPORTED_KINDS = ("stt", "tts", "embedding")


def slugify_plugin_name(raw: str) -> str:
    """Normalize a plugin directory or manifest name into a URL-safe slug."""
    cleaned = raw.strip().lower()
    for prefix in ("cn-plugin-", "cn_plugin_", "plugin-", "plugin_"):
        if cleaned.startswith(prefix) and len(cleaned) > len(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    slug = re.sub(r"[^a-z0-9]+", "-", cleaned).strip("-")
    return slug or "plugin"


class ProviderResolutionError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass
class LoadedPlugin:
    slug: str
    folder: Path
    manifest: PluginManifest
    plugin: PluginBase


@dataclass
class ProviderRecord:
    plugin_slug: str
    plugin_guid: str
    plugin_name: str
    provider: ModelProviderDefinition

    @property
    def canonical_id(self) -> str:
        return f"{self.plugin_slug}/{self.provider['id']}"


@dataclass
class LoadedProvider:
    plugin_slug: str
    plugin_guid: str
    plugin_name: str
    provider_id: str
    kind: str
    label: str
    provider: ModelProviderDefinition
    pool: "ModelPool"
    plugin_settings: dict[str, Any]
    provider_config: dict[str, Any]
    raw_voice_settings_config: list[SettingsGrid]
    filtered_voice_settings_config: list[SettingsGrid]
    blocked_voice_settings: frozenset[str]
    allowed_voice_settings: frozenset[str] | None
    explicitly_denied_voice_settings: frozenset[str] = field(default_factory=frozenset)
    exposed_file_policies: dict[str, ExposedFilePolicy] = field(default_factory=dict)
    use_short_endpoint: bool = True

    @property
    def canonical_id(self) -> str:
        return f"{self.plugin_slug}/{self.provider_id}"

    @property
    def primary_model(self) -> STTModel | TTSModel | EmbeddingModel:
        return self.pool.models[0]

    def catalog_entry(self) -> dict[str, Any]:
        invoke_segment = "embeddings" if self.kind == "embedding" else self.kind
        short_invoke = f"/api/v1/{invoke_segment}/{self.plugin_slug}"
        short_schema = f"/api/v1/{self.kind}/{self.plugin_slug}/schema"
        qualified_invoke = f"/api/v1/{invoke_segment}/{self.plugin_slug}/{self.provider_id}"
        qualified_schema = f"/api/v1/{self.kind}/{self.plugin_slug}/{self.provider_id}/schema"
        endpoints: dict[str, str] = {
            "invoke": short_invoke if self.use_short_endpoint else qualified_invoke,
            "schema": short_schema if self.use_short_endpoint else qualified_schema,
        }
        if self.use_short_endpoint:
            endpoints["invoke_qualified"] = qualified_invoke
            endpoints["schema_qualified"] = qualified_schema
        if self.kind == "stt":
            short_stream = f"/api/v1/stt/{self.plugin_slug}/stream"
            qualified_stream = f"/api/v1/stt/{self.plugin_slug}/{self.provider_id}/stream"
            endpoints["stream"] = short_stream if self.use_short_endpoint else qualified_stream
            if self.use_short_endpoint:
                endpoints["stream_qualified"] = qualified_stream
        entry: dict[str, Any] = {
            "id": self.canonical_id,
            "plugin": self.plugin_slug,
            "plugin_guid": self.plugin_guid,
            "plugin_name": self.plugin_name,
            "model": self.provider_id,
            "kind": self.kind,
            "label": self.label,
            "concurrency": self.pool.size,
            "endpoints": endpoints,
        }
        if self.kind == "stt":
            entry["streaming"] = True
            entry["native_streaming"] = is_streaming_stt_model(self.primary_model)
            entry["audio"] = {
                "sample_rate": STT_STREAM_SAMPLE_RATE,
                "channels": STT_STREAM_CHANNELS,
                "sample_width": STT_STREAM_SAMPLE_WIDTH,
                "encoding": "pcm_s16le",
                "transports": ["http", "websocket"],
            }
        if self.kind == "tts":
            entry["audio"] = {
                "sample_rate": 24000,
                "channels": 1,
                "sample_width": 2,
                "formats": ["pcm", "wav"],
                "default_format": self.provider_config.get("response_format", "wav"),
            }
            entry["voice_settings_config"] = deepcopy(self.filtered_voice_settings_config)
            entry["voice_settings_schema"] = voice_settings_json_schema(self.filtered_voice_settings_config)
            if self.provider.get("handles_speech_presentation"):
                entry["handles_speech_presentation"] = True
        return entry


@dataclass(order=True)
class _ModelWaiter:
    rank: int
    seq: int
    event: threading.Event = field(compare=False, default_factory=threading.Event)
    loop: asyncio.AbstractEventLoop | None = field(compare=False, default=None)
    future: asyncio.Future[Any] | None = field(compare=False, default=None)
    cancelled: bool = field(compare=False, default=False)
    model: STTModel | TTSModel | EmbeddingModel | None = field(compare=False, default=None)


class ModelPool:
    """A fixed set of independently created model instances leased per request with priority queueing."""

    def __init__(self, models: list[STTModel | TTSModel | EmbeddingModel]):
        if not models:
            raise ValueError("A model pool must contain at least one model")
        self.models = models
        self._available: deque[STTModel | TTSModel | EmbeddingModel] = deque(models)
        self._waiters: list[_ModelWaiter] = []
        self._seq = 0
        self._lock = threading.Lock()

    @property
    def size(self) -> int:
        return len(self.models)

    def acquire(
        self,
        timeout: float | None = None,
        *,
        priority: Priority = "realtime",
        fail_fast: bool = False,
    ) -> STTModel | TTSModel | EmbeddingModel:
        rank = PRIORITY_RANK.get(priority, 0)
        with self._lock:
            while self._waiters and self._waiters[0].cancelled:
                heapq.heappop(self._waiters)
            if self._available and not self._waiters:
                return self._available.popleft()
            if fail_fast:
                raise OverloadedError(f"Model pool exhausted ({self.size}/{self.size} in use)")
            self._seq += 1
            waiter = _ModelWaiter(rank=rank, seq=self._seq)
            heapq.heappush(self._waiters, waiter)

        acquired = waiter.event.wait(timeout=timeout)
        if acquired and waiter.model is not None:
            return waiter.model

        with self._lock:
            if waiter.model is not None:
                return waiter.model
            waiter.cancelled = True
        raise queue.Empty

    async def acquire_async(
        self,
        timeout: float | None = None,
        *,
        priority: Priority = "realtime",
        fail_fast: bool = False,
    ) -> STTModel | TTSModel | EmbeddingModel:
        rank = PRIORITY_RANK.get(priority, 0)
        loop = asyncio.get_running_loop()
        with self._lock:
            while self._waiters and self._waiters[0].cancelled:
                heapq.heappop(self._waiters)
            if self._available and not self._waiters:
                return self._available.popleft()
            if fail_fast:
                raise OverloadedError(f"Model pool exhausted ({self.size}/{self.size} in use)")
            self._seq += 1
            future: asyncio.Future[Any] = loop.create_future()
            waiter = _ModelWaiter(rank=rank, seq=self._seq, loop=loop, future=future)
            heapq.heappush(self._waiters, waiter)

        try:
            if timeout is not None:
                return await asyncio.wait_for(asyncio.shield(future), timeout=timeout)
            return await future
        except (asyncio.CancelledError, asyncio.TimeoutError) as exc:
            granted_model: STTModel | TTSModel | EmbeddingModel | None = None
            with self._lock:
                if waiter.model is not None:
                    granted_model = waiter.model
                else:
                    waiter.cancelled = True
            if granted_model is not None:
                self.release(granted_model)
            if isinstance(exc, asyncio.TimeoutError):
                raise queue.Empty from exc
            raise

    def release(self, model: STTModel | TTSModel | EmbeddingModel) -> None:
        with self._lock:
            while self._waiters:
                waiter = heapq.heappop(self._waiters)
                if waiter.cancelled:
                    continue
                if waiter.future is not None and waiter.loop is not None:
                    def _resolve(
                        fut: asyncio.Future[Any] = waiter.future,
                        val: STTModel | TTSModel | EmbeddingModel = model,
                    ) -> None:
                        if not fut.done():
                            fut.set_result(val)

                    try:
                        waiter.model = model
                        waiter.loop.call_soon_threadsafe(_resolve)
                        return
                    except RuntimeError:
                        waiter.model = None
                        waiter.cancelled = True
                        continue
                waiter.model = model
                waiter.event.set()
                return
            self._available.append(model)

    @contextmanager
    def lease(
        self,
        *,
        priority: Priority = "realtime",
        fail_fast: bool = False,
        timeout: float | None = None,
    ) -> Iterator[STTModel | TTSModel | EmbeddingModel]:
        model = self.acquire(timeout=timeout, priority=priority, fail_fast=fail_fast)
        try:
            yield model
        finally:
            self.release(model)


class PluginHost:
    MAX_MODEL_CONCURRENCY = 64
    MAX_HOST_CONCURRENCY = 256

    def __init__(self, plugins_dir: str | Path, settings: dict[str, Any]):
        self.plugins_dir = Path(plugins_dir)
        self.settings = settings
        self.plugins: list[LoadedPlugin] = []
        self.providers: list[ProviderRecord] = []
        self.failed_plugins: list[dict[str, Any]] = []
        self.loaded_providers: dict[tuple[str, str], LoadedProvider] = {}
        self.default_providers: dict[str, LoadedProvider | None] = {kind: None for kind in SUPPORTED_KINDS}
        self.model_pools: dict[str, ModelPool | None] = {kind: None for kind in SUPPORTED_KINDS}
        self.request_limiter: PriorityConcurrencyLimiter | None = self._build_request_limiter(settings)
        self.stt_model: STTModel | None = None
        self.tts_model: TTSModel | None = None
        self.embedding_model: EmbeddingModel | None = None

    @classmethod
    def _build_request_limiter(cls, settings: dict[str, Any]) -> PriorityConcurrencyLimiter | None:
        raw_limit = settings.get("max_concurrent_requests")
        if raw_limit is None:
            return None
        if (
            isinstance(raw_limit, bool)
            or not isinstance(raw_limit, int)
            or not 1 <= raw_limit <= cls.MAX_HOST_CONCURRENCY
        ):
            raise ValueError(
                f"max_concurrent_requests must be an integer between 1 and {cls.MAX_HOST_CONCURRENCY}"
            )
        return PriorityConcurrencyLimiter(raw_limit)

    def _validate_concurrency(self, concurrency: Any, label: str) -> int:
        if (
            isinstance(concurrency, bool)
            or not isinstance(concurrency, int)
            or not 1 <= concurrency <= self.MAX_MODEL_CONCURRENCY
        ):
            raise ValueError(f"{label} must be an integer between 1 and {self.MAX_MODEL_CONCURRENCY}")
        return concurrency

    def _find_loaded_plugin_for_config(self, raw_slug: str, plugin_cfg: dict[str, Any]) -> LoadedPlugin | None:
        cfg_guid = plugin_cfg.get("guid")
        if cfg_guid:
            return next((p for p in self.plugins if p.manifest.guid == cfg_guid), None)
        norm_slug = slugify_plugin_name(raw_slug)
        for loaded in self.plugins:
            folder_slug = slugify_plugin_name(loaded.folder.name)
            manifest_slug = slugify_plugin_name(loaded.manifest.name or loaded.folder.name)
            if norm_slug in (loaded.slug, folder_slug, manifest_slug):
                return loaded
        return None

    def _migrate_plugin_settings_dict(self, plugin: PluginBase, raw_settings: dict[str, Any]) -> dict[str, Any]:
        migrated = deepcopy(raw_settings)
        try:
            settings_version = max(0, int(migrated.get("settings_version", 0)))
        except (TypeError, ValueError):
            settings_version = 0
        target_version = max(0, int(plugin.settings_schema_version))
        while settings_version < target_version:
            plugin.migrate_settings(migrated, settings_version)
            settings_version += 1
            migrated["settings_version"] = settings_version
        return migrated

    def _allocate_slug(self, base_slug: str) -> str:
        existing = {loaded.slug for loaded in self.plugins}
        if base_slug not in existing:
            return base_slug
        suffix = 2
        while f"{base_slug}-{suffix}" in existing:
            suffix += 1
        return f"{base_slug}-{suffix}"

    def load(self) -> "PluginHost":
        plugins_dir = self.plugins_dir.resolve()
        if str(plugins_dir) not in sys.path:
            sys.path.insert(0, str(plugins_dir))

        if not plugins_dir.exists():
            log("warning", f"Plugins directory does not exist: {plugins_dir}")
            return self

        for manifest_path in sorted(plugins_dir.glob("*/manifest.json")):
            self._load_plugin(manifest_path)

        self._register_providers()
        self._load_configured_providers()
        self._mark_short_endpoints()
        self._resolve_defaults()
        return self

    def _load_plugin(self, manifest_path: Path) -> None:
        manifest: PluginManifest | None = None
        try:
            plugin_dir = manifest_path.parent.resolve()
            with manifest_path.open("r", encoding="utf-8") as f:
                manifest = PluginManifest(json.load(f))

            deps_dir = plugin_dir / "deps"
            if deps_dir.exists() and str(deps_dir) not in sys.path:
                sys.path.insert(0, str(deps_dir))

            entrypoint = manifest.entrypoint
            if not entrypoint.endswith(".py"):
                raise ValueError(f"Plugin entrypoint is not a Python file: {entrypoint}")

            entrypoint_path = plugin_dir / entrypoint
            if not entrypoint_path.exists():
                raise FileNotFoundError(f"Plugin entrypoint not found: {entrypoint_path}")

            module_name = f"{plugin_dir.name}.{entrypoint[:-3]}"
            module = importlib.import_module(module_name)

            plugin_class: type[PluginBase] | None = None
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if isinstance(attr, type) and issubclass(attr, PluginBase) and attr is not PluginBase:
                    plugin_class = attr
                    break

            if plugin_class is None:
                raise TypeError("No PluginBase subclass found")

            plugin = plugin_class(manifest)

            legacy_settings = self.settings.get("plugin_settings", {}).get(manifest.guid, {})
            base_settings = dict(legacy_settings) if isinstance(legacy_settings, dict) else {}
            migrated = self._migrate_plugin_settings_dict(plugin, base_settings)
            plugin.settings = migrated
            if migrated != base_settings:
                self.settings.setdefault("plugin_settings", {})[manifest.guid] = migrated

            slug = self._allocate_slug(slugify_plugin_name(plugin_dir.name))
            self.plugins.append(LoadedPlugin(slug=slug, folder=plugin_dir, manifest=manifest, plugin=plugin))
            log("info", f"Loaded plugin {manifest.name} ({manifest.guid}) as '{slug}'")
        except Exception as exc:
            self.failed_plugins.append(
                {
                    "file": os.fspath(manifest_path),
                    "manifest": manifest.__dict__ if manifest else None,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            log("error", f"Failed to load plugin at {manifest_path}: {exc}")

    def _register_providers(self) -> None:
        self.providers = []
        for loaded in self.plugins:
            if not loaded.plugin.model_providers:
                continue
            for provider in loaded.plugin.model_providers:
                self.providers.append(
                    ProviderRecord(
                        plugin_slug=loaded.slug,
                        plugin_guid=loaded.manifest.guid,
                        plugin_name=loaded.manifest.name,
                        provider=provider,
                    )
                )
                log(
                    "info",
                    f"Registered {provider['kind']} provider {loaded.slug}/{provider['id']}",
                )

    def _effective_plugin_settings(self, loaded: LoadedPlugin, override: dict[str, Any] | None = None) -> dict[str, Any]:
        base = dict(loaded.plugin.settings) if isinstance(loaded.plugin.settings, dict) else {}
        if not base:
            raw = self.settings.get("plugin_settings", {}).get(loaded.manifest.guid, {})
            base = dict(raw) if isinstance(raw, dict) else {}
        if override:
            merged = {**base, **override}
            return self._migrate_plugin_settings_dict(loaded.plugin, merged)
        return base

    def _build_loaded_provider(
        self,
        *,
        loaded: LoadedPlugin,
        alias_slug: str,
        provider_def: ModelProviderDefinition,
        provider_id: str,
        concurrency: int,
        plugin_settings: dict[str, Any],
        provider_config: dict[str, Any],
    ) -> LoadedProvider:
        kind = provider_def["kind"]
        actual_provider_id = provider_def["id"]
        canonical = f"{alias_slug}/{provider_id}"

        models = [
            self._create_model_for_plugin(
                loaded.plugin,
                provider_def,
                actual_provider_id,
                plugin_settings,
                canonical,
            )
            for _ in range(concurrency)
        ]
        pool = ModelPool(models)

        global_blocked = self.settings.get("blocked_voice_settings") or []
        vs_cfg = provider_config.get("voice_settings")
        vs_cfg = vs_cfg if isinstance(vs_cfg, dict) else {}
        extra_blocked = vs_cfg.get("deny") or vs_cfg.get("blocked") or []
        explicitly_denied = frozenset(str(k) for k in global_blocked) | frozenset(str(k) for k in extra_blocked)
        blocked = DEFAULT_BLOCKED_VOICE_SETTINGS | explicitly_denied
        raw_allow = vs_cfg.get("allow")
        allowed = frozenset(str(k) for k in raw_allow) if isinstance(raw_allow, list) else None
        raw_options = vs_cfg.get("options")
        option_filters = raw_options if isinstance(raw_options, dict) else None

        # Opt-in file exposure: global file_settings[alias_slug | guid | canonical_id] merged with voice_settings.files
        merged_files_cfg: dict[str, Any] = {}
        global_file_cfg = self.settings.get("file_settings")
        if isinstance(global_file_cfg, dict):
            for lookup_key in (loaded.slug, alias_slug, loaded.manifest.guid, canonical):
                entry_cfg = global_file_cfg.get(lookup_key)
                if isinstance(entry_cfg, dict):
                    merged_files_cfg.update(entry_cfg)
        provider_files_cfg = vs_cfg.get("files")
        if isinstance(provider_files_cfg, dict):
            merged_files_cfg.update(provider_files_cfg)
        exposed_files = parse_exposed_file_policies(merged_files_cfg)

        raw_grids_override = None
        get_voice_cfg = getattr(loaded.plugin, "get_voice_settings_config", None)
        if callable(get_voice_cfg):
            raw_grids_override = get_voice_cfg(actual_provider_id, plugin_settings)
        if raw_grids_override is None and models:
            model_voice_cfg = getattr(models[0], "voice_settings_config", None)
            if model_voice_cfg is not None:
                raw_grids_override = model_voice_cfg
        raw_grids = list(
            raw_grids_override
            if raw_grids_override is not None
            else (provider_def.get("voice_settings_config") or [])
        )
        filtered_grids = filter_voice_settings_config(
            raw_grids,
            blocked_keys=blocked,
            explicitly_denied=explicitly_denied,
            allowed_keys=allowed,
            exposed_files=exposed_files,
            option_filters=option_filters,
        )

        label = str(provider_config.get("label") or provider_def.get("label") or provider_id)
        return LoadedProvider(
            plugin_slug=alias_slug,
            plugin_guid=loaded.manifest.guid,
            plugin_name=loaded.manifest.name,
            provider_id=provider_id,
            kind=kind,
            label=label,
            provider=provider_def,
            pool=pool,
            plugin_settings=plugin_settings,
            provider_config=dict(provider_config),
            raw_voice_settings_config=raw_grids,
            filtered_voice_settings_config=filtered_grids,
            blocked_voice_settings=blocked,
            allowed_voice_settings=allowed,
            explicitly_denied_voice_settings=explicitly_denied,
            exposed_file_policies=exposed_files,
        )

    def _create_model_for_plugin(
        self,
        plugin: PluginBase,
        provider_def: ModelProviderDefinition,
        provider_id: str,
        plugin_settings: dict[str, Any],
        canonical_label: str,
    ) -> STTModel | TTSModel | EmbeddingModel:
        kind = provider_def["kind"]
        grids: list[SettingsGrid] = []
        if plugin.settings_config is not None:
            grids.extend(plugin.settings_config.get("grids", []))
        grids.extend(provider_def.get("settings_config", []))
        grids.extend(provider_def.get("voice_settings_config", []))
        has_file_fields = any(
            field.get("type") == "file"
            for grid in grids
            for field in settings_fields(grid.get("fields", []))
        )
        effective_settings = hydrate_file_settings(grids, plugin_settings, strict=True) if has_file_fields else plugin_settings
        model = plugin.create_model(provider_id, effective_settings)
        expected_types = {
            "stt": STTModel,
            "tts": TTSModel,
            "embedding": EmbeddingModel,
        }
        expected_type = expected_types[kind]
        if not isinstance(model, expected_type):
            raise TypeError(
                f"Provider {canonical_label} returned {type(model).__name__}, expected {expected_type.__name__}"
            )
        log("info", f"Created {kind} model {canonical_label}")
        return model

    def _load_configured_providers(self) -> None:
        self.loaded_providers = {}

        # 1. Multi-plugin / multi-instance configuration: settings["plugins"][alias_slug]
        #    Multiple entries may share the same plugin `guid` with different `settings`
        #    (e.g. `phonon-tts` with Apache-2.0 English weights and `phonon-tts-non-commercial`
        #    with CC BY-NC multilingual weights).
        plugins_cfg = self.settings.get("plugins")
        if isinstance(plugins_cfg, dict) and plugins_cfg:
            for raw_slug, raw_plugin_cfg in plugins_cfg.items():
                plugin_cfg = raw_plugin_cfg if isinstance(raw_plugin_cfg, dict) else {}
                if plugin_cfg.get("enabled", True) is False:
                    continue
                alias_slug = slugify_plugin_name(str(raw_slug))
                loaded = self._find_loaded_plugin_for_config(str(raw_slug), plugin_cfg)
                if loaded is None:
                    log("warning", f"Configured plugin '{raw_slug}' (guid={plugin_cfg.get('guid')}) not found")
                    continue

                supported_defs = [
                    p for p in (loaded.plugin.model_providers or []) if p.get("kind") in SUPPORTED_KINDS
                ]
                alias_settings = self._effective_plugin_settings(
                    loaded,
                    plugin_cfg.get("settings") if isinstance(plugin_cfg.get("settings"), dict) else None,
                )

                providers_cfg = plugin_cfg.get("providers")
                if isinstance(providers_cfg, dict) and providers_cfg:
                    for prov_key, raw_prov_cfg in providers_cfg.items():
                        prov_cfg = raw_prov_cfg if isinstance(raw_prov_cfg, dict) else {}
                        if prov_cfg.get("enabled", True) is False:
                            continue
                        target_id = str(prov_cfg.get("provider_id") or prov_key)
                        provider_def = next((p for p in supported_defs if p["id"] == target_id), None)
                        if provider_def is None:
                            log("warning", f"Configured provider {alias_slug}/{prov_key} (id={target_id}) not found")
                            continue
                        merged_prov_cfg = {
                            **{
                                k: v
                                for k, v in plugin_cfg.items()
                                if k in ("voice", "response_format", "voice_settings", "label")
                            },
                            **prov_cfg,
                        }
                        prov_settings = alias_settings
                        if isinstance(prov_cfg.get("settings"), dict):
                            prov_settings = self._migrate_plugin_settings_dict(
                                loaded.plugin,
                                {**alias_settings, **prov_cfg["settings"]},
                            )
                        concurrency = self._validate_concurrency(
                            prov_cfg.get("concurrency", plugin_cfg.get("concurrency", 1)),
                            f"plugins.{alias_slug}.providers.{prov_key}.concurrency",
                        )
                        built = self._build_loaded_provider(
                            loaded=loaded,
                            alias_slug=alias_slug,
                            provider_def=provider_def,
                            provider_id=str(prov_key),
                            concurrency=concurrency,
                            plugin_settings=prov_settings,
                            provider_config=merged_prov_cfg,
                        )
                        self.loaded_providers[(built.plugin_slug, built.provider_id)] = built
                else:
                    # Shorthand: no nested `providers:` map — instantiate all supported providers
                    # (or an explicitly named `provider_id`/`provider`) using this alias's config.
                    explicit_pid = str(plugin_cfg.get("provider_id") or plugin_cfg.get("provider") or "").strip()
                    targets = (
                        [p for p in supported_defs if p["id"] == explicit_pid]
                        if explicit_pid
                        else supported_defs
                    )
                    if not targets:
                        log("warning", f"No supported providers found for configured plugin '{alias_slug}'")
                        continue
                    concurrency = self._validate_concurrency(
                        plugin_cfg.get("concurrency", 1),
                        f"plugins.{alias_slug}.concurrency",
                    )
                    for provider_def in targets:
                        built = self._build_loaded_provider(
                            loaded=loaded,
                            alias_slug=alias_slug,
                            provider_def=provider_def,
                            provider_id=provider_def["id"],
                            concurrency=concurrency,
                            plugin_settings=alias_settings,
                            provider_config=plugin_cfg,
                        )
                        self.loaded_providers[(built.plugin_slug, built.provider_id)] = built

        # 2. Legacy single-provider configuration: settings["stt"|"tts"|"embedding"]
        for kind in SUPPORTED_KINDS:
            kind_cfg = self.settings.get(kind)
            if not isinstance(kind_cfg, dict):
                continue
            provider_ref = str(kind_cfg.get("provider", "") or "").strip()
            if not provider_ref:
                continue
            record = self._find_registered_record(kind, provider_ref)
            if record is None:
                log("warning", f"No {kind} provider found for {provider_ref}")
                continue
            key = (record.plugin_slug, record.provider["id"])
            if key in self.loaded_providers:
                continue
            loaded = next((item for item in self.plugins if item.manifest.guid == record.plugin_guid), None)
            if loaded is None:
                continue
            concurrency = self._validate_concurrency(kind_cfg.get("concurrency", 1), f"{kind}.concurrency")
            built = self._build_loaded_provider(
                loaded=loaded,
                alias_slug=record.plugin_slug,
                provider_def=record.provider,
                provider_id=record.provider["id"],
                concurrency=concurrency,
                plugin_settings=self._effective_plugin_settings(loaded),
                provider_config=kind_cfg,
            )
            self.loaded_providers[key] = built

    def _mark_short_endpoints(self) -> None:
        counts: dict[tuple[str, str], int] = {}
        for prov in self.loaded_providers.values():
            key = (prov.kind, prov.plugin_slug)
            counts[key] = counts.get(key, 0) + 1
        for prov in self.loaded_providers.values():
            prov.use_short_endpoint = counts.get((prov.kind, prov.plugin_slug), 0) == 1

    def _find_registered_record(self, kind: str, provider_ref: str) -> ProviderRecord | None:
        if "/" in provider_ref:
            plugin_ref, model_id = provider_ref.split("/", 1)
            return next(
                (
                    r
                    for r in self.providers
                    if r.provider["kind"] == kind
                    and r.provider["id"] == model_id
                    and (r.plugin_slug == plugin_ref or r.plugin_guid == plugin_ref)
                ),
                None,
            )
        return next(
            (r for r in self.providers if r.provider["kind"] == kind and r.provider["id"] == provider_ref),
            None,
        )

    def _resolve_defaults(self) -> None:
        defaults_cfg = self.settings.get("defaults")
        defaults_cfg = defaults_cfg if isinstance(defaults_cfg, dict) else {}

        for kind in SUPPORTED_KINDS:
            chosen: LoadedProvider | None = None
            ref = str(defaults_cfg.get(kind) or self.settings.get(kind, {}).get("provider") or "").strip()
            if ref:
                try:
                    chosen = self.resolve_provider(kind, ref)
                except ProviderResolutionError:
                    chosen = None
            if chosen is None:
                chosen = next((p for p in self.loaded_providers.values() if p.kind == kind), None)

            self.default_providers[kind] = chosen
            self.model_pools[kind] = chosen.pool if chosen is not None else None
            setattr(self, f"{kind}_model", chosen.primary_model if chosen is not None else None)

    def get_provider(self, kind: str, plugin_ref: str, model_id: str) -> LoadedProvider | None:
        """Exact lookup for two-segment custom URLs `/api/v1/{kind}/{plugin}/{model}`."""
        direct = self.loaded_providers.get((plugin_ref, model_id))
        if direct is not None and direct.kind == kind:
            return direct
        for provider in self.loaded_providers.values():
            if provider.kind == kind and provider.provider_id == model_id and provider.plugin_guid == plugin_ref:
                return provider
        return None

    def get_provider_by_plugin(self, kind: str, plugin_ref: str) -> LoadedProvider:
        """Lookup for single-segment custom URLs `/api/v1/{kind}/{plugin}`."""
        matches = [
            p
            for p in self.loaded_providers.values()
            if p.kind == kind and (p.plugin_slug == plugin_ref or p.plugin_guid == plugin_ref)
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            choices = ", ".join(sorted(p.canonical_id for p in matches))
            raise ProviderResolutionError(
                409,
                f"Plugin '{plugin_ref}' exposes multiple {kind.upper()} models; specify '<plugin>/<model>': {choices}",
            )
        raise ProviderResolutionError(404, f"{kind.upper()} provider not loaded: {plugin_ref}")

    def resolve_provider(self, kind: str, model_ref: str | None = None) -> LoadedProvider:
        """Resolve a provider for OpenAI-compatible requests (`plugin/model`, `plugin`, bare `model`, or default)."""
        ref = (model_ref or "").strip()
        if not ref:
            default_provider = self.default_providers.get(kind)
            if default_provider is None:
                raise ProviderResolutionError(503, f"{kind.upper()} model is not available")
            return default_provider

        if "/" in ref:
            plugin_ref, model_id = ref.split("/", 1)
            provider = self.get_provider(kind, plugin_ref, model_id)
            if provider is None:
                raise ProviderResolutionError(404, f"{kind.upper()} model not loaded: {ref}")
            return provider

        # 1. Exact plugin alias match when that alias has one provider of this kind
        #    (e.g. "phonon-tts" vs "phonon-tts-non-commercial").
        slug_matches = [p for p in self.loaded_providers.values() if p.kind == kind and p.plugin_slug == ref]
        if len(slug_matches) == 1:
            return slug_matches[0]
        if len(slug_matches) > 1:
            choices = ", ".join(sorted(p.canonical_id for p in slug_matches))
            raise ProviderResolutionError(
                409,
                f"Ambiguous {kind.upper()} plugin '{ref}'. Specify '<plugin>/<model>': {choices}",
            )

        # 2. Fallback: unambiguous bare provider_id match for legacy OpenAI clients.
        matches = [p for p in self.loaded_providers.values() if p.kind == kind and p.provider_id == ref]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            choices = ", ".join(sorted(p.canonical_id for p in matches))
            raise ProviderResolutionError(
                409,
                f"Ambiguous {kind.upper()} model '{ref}'. Specify '<plugin>/<model>': {choices}",
            )

        if not any(p.kind == kind for p in self.loaded_providers.values()):
            raise ProviderResolutionError(503, f"{kind.upper()} model is not available")
        raise ProviderResolutionError(404, f"{kind.upper()} model not loaded: {ref}")

    def create_model(self, provider_id: str, expected_kind: str) -> STTModel | TTSModel | EmbeddingModel | None:
        if not provider_id:
            return None
        record = self._find_registered_record(expected_kind, provider_id)
        if record is None:
            log("warning", f"No {expected_kind} provider found for {provider_id}")
            return None
        loaded = next((item for item in self.plugins if item.manifest.guid == record.plugin_guid), None)
        if loaded is None:
            return None
        return self._create_model_for_plugin(
            loaded.plugin,
            record.provider,
            record.provider["id"],
            self._effective_plugin_settings(loaded),
            record.canonical_id,
        )

    def create_model_pool(self, provider_id: str, expected_kind: str) -> ModelPool | None:
        if not provider_id:
            return None
        model_settings = self.settings.get(expected_kind, {})
        concurrency = self._validate_concurrency(model_settings.get("concurrency", 1), f"{expected_kind}.concurrency")
        models = [self.create_model(provider_id, expected_kind) for _ in range(concurrency)]
        if any(model is None for model in models):
            return None
        return ModelPool([m for m in models if m is not None])

    def catalog(self) -> dict[str, Any]:
        return {
            "defaults": {
                kind: provider.canonical_id if provider is not None else None
                for kind, provider in self.default_providers.items()
            },
            "providers": [provider.catalog_entry() for provider in self.loaded_providers.values()],
        }

    def model_list(self) -> list[dict[str, Any]]:
        if self.loaded_providers:
            return [
                {
                    "id": provider.canonical_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": provider.plugin_name,
                    "plugin": provider.plugin_slug,
                    "model": provider.provider_id,
                    "kind": provider.kind,
                }
                for provider in self.loaded_providers.values()
                if provider.kind in SUPPORTED_KINDS
            ]
        return [
            {
                "id": record.canonical_id,
                "object": "model",
                "created": 0,
                "owned_by": record.plugin_name,
                "plugin": record.plugin_slug,
                "model": record.provider["id"],
                "kind": record.provider["kind"],
            }
            for record in self.providers
            if record.provider["kind"] in SUPPORTED_KINDS
        ]
