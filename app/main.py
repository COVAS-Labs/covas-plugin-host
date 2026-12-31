from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Literal

import contextlib
import inspect
import json
import math
import threading
import time
from pathlib import Path
from uuid import uuid4
from collections.abc import Iterator

import anyio
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.datastructures import MutableHeaders, UploadFile as StarletteUploadFile
from starlette.requests import ClientDisconnect

from .auth import verify_request, verify_websocket_request
from .audio import adjust_pcm_speed, decode_upload_to_audio_data
from .concurrency import OverloadedError, Priority, parse_priority_headers
from .config import load_settings
from .plugin_loader import (
    LoadedProvider,
    ModelPool,
    PluginHost,
    ProviderResolutionError,
    SUPPORTED_KINDS,
)
from .stt_streaming import (
    PCMStreamNormalizer,
    STT_STREAM_CHANNELS,
    STT_STREAM_SAMPLE_RATE,
    STT_STREAM_SAMPLE_WIDTH,
    close_stt_stream,
    is_streaming_stt_model,
    open_stt_stream,
    transcribe_audio,
    validate_stt_options,
)
from .voice_settings import (
    DEFAULT_BLOCKED_VOICE_SETTINGS,
    DEFAULT_MAX_REMOTE_FILE_BYTES,
    VoiceSettingsValidationError,
    editable_voice_fields,
    resolve_effective_voice_settings,
)
from lib.Logger import log
from lib.PluginSettingDefinitions import FileValidationError, PluginFile


class SpeechRequest(BaseModel):
    model: str | None = None
    input: str = Field(min_length=1)
    voice: str | None = None
    voice_settings: dict[str, Any] | None = None
    response_format: Literal["wav", "pcm"] | None = None
    speed: float | None = Field(default=None, ge=0.25, le=4.0)


class CustomSpeechRequest(BaseModel):
    text: str = Field(min_length=1)
    voice_settings: dict[str, Any] | None = None
    response_format: Literal["wav", "pcm"] | None = None
    speed: float | None = Field(default=None, ge=0.25, le=4.0)


class EmbeddingsRequest(BaseModel):
    input: str | list[str]
    model: str | None = None


class CustomEmbeddingsRequest(BaseModel):
    input: str | list[str]


DEFAULT_SETTINGS_FILE: Path | None = None
DEFAULT_PLUGINS_DIR: Path | None = None
settings: dict[str, Any] = {}
host: PluginHost | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global settings, host
    app.state.startup_error = None
    try:
        settings = load_settings(
            default_settings_file=DEFAULT_SETTINGS_FILE,
            default_plugins_dir=DEFAULT_PLUGINS_DIR,
        )
        app.state.settings = settings
        host = PluginHost(settings["plugins_dir"], settings).load()
    except Exception as exc:
        app.state.startup_error = str(exc)
        raise
    yield


def _elapsed_ms(started_at: float) -> float:
    return (time.perf_counter() - started_at) * 1000


class RequestInstrumentationMiddleware:
    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = uuid4().hex
        started_at = time.perf_counter()
        method = scope["method"]
        path = scope["path"]
        status: int | None = None
        bytes_sent = 0
        first_byte_ms: float | None = None
        response_started = False
        request_completed = False

        async def send_instrumented(message: dict[str, Any]) -> None:
            nonlocal status, bytes_sent, first_byte_ms, response_started, request_completed
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message).append("X-Request-ID", request_id)
                response_started = True
                log(
                    "info",
                    "event=response_started",
                    f"request_id={request_id}",
                    f"method={method}",
                    f"path={path}",
                    f"status={status}",
                    f"duration_ms={_elapsed_ms(started_at):.1f}",
                )
            elif message["type"] == "http.response.body":
                body = message.get("body", b"")
                if body:
                    bytes_sent += len(body)
                    if first_byte_ms is None:
                        first_byte_ms = _elapsed_ms(started_at)
                        log(
                            "info",
                            "event=response_first_byte",
                            f"request_id={request_id}",
                            f"method={method}",
                            f"path={path}",
                            f"status={status}",
                            f"ttfb_ms={first_byte_ms:.1f}",
                        )

            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                request_completed = True
                ttfb = f"{first_byte_ms:.1f}" if first_byte_ms is not None else "none"
                log(
                    "info",
                    "event=request_completed",
                    f"request_id={request_id}",
                    f"method={method}",
                    f"path={path}",
                    f"status={status}",
                    f"duration_ms={_elapsed_ms(started_at):.1f}",
                    f"ttfb_ms={ttfb}",
                    f"bytes_sent={bytes_sent}",
                    "outcome=completed",
                )

        try:
            await self.app(scope, receive, send_instrumented)
        except Exception as exc:
            log(
                "error",
                "event=request_failed",
                f"request_id={request_id}",
                f"method={method}",
                f"path={path}",
                f"error={type(exc).__name__}",
                f"duration_ms={_elapsed_ms(started_at):.1f}",
            )
            raise
        finally:
            if response_started and not request_completed:
                ttfb = f"{first_byte_ms:.1f}" if first_byte_ms is not None else "none"
                log(
                    "info",
                    "event=request_completed",
                    f"request_id={request_id}",
                    f"method={method}",
                    f"path={path}",
                    f"status={status}",
                    f"duration_ms={_elapsed_ms(started_at):.1f}",
                    f"ttfb_ms={ttfb}",
                    f"bytes_sent={bytes_sent}",
                    "outcome=interrupted",
                )


app = FastAPI(title="COVAS Plugin Host", version="0.6.0", lifespan=lifespan)
app.add_middleware(RequestInstrumentationMiddleware)


def _next_chunk(iterator: Iterator[bytes]) -> tuple[bool, bytes]:
    try:
        return True, next(iterator)
    except StopIteration:
        return False, b""


def _finite_embedding(values: list[float]) -> list[float]:
    return [float(value) if math.isfinite(float(value)) else 0.0 for value in values]


def _audio_duration_sec(audio: Any) -> float | None:
    frame_data = getattr(audio, "frame_data", None)
    sample_rate = getattr(audio, "sample_rate", None)
    sample_width = getattr(audio, "sample_width", None)
    if isinstance(frame_data, (bytes, bytearray)) and sample_rate and sample_width:
        denom = float(sample_rate) * float(sample_width)
        if denom > 0:
            return round(len(frame_data) / denom, 3)
    return None


def _enforce_max_stt_audio_duration(duration_sec: float | None) -> None:
    max_stt_audio_sec = settings.get("max_stt_audio_sec", 60.0)
    if (
        max_stt_audio_sec
        and max_stt_audio_sec > 0
        and duration_sec is not None
        and duration_sec > max_stt_audio_sec
    ):
        raise HTTPException(
            status_code=413,
            detail=f"Audio duration ({duration_sec:.1f}s) exceeds maximum allowed ({max_stt_audio_sec:.1f}s)",
        )


def _resolve_target(
    current: PluginHost,
    kind: str,
    *,
    plugin_ref: str | None = None,
    model_ref: str | None = None,
) -> tuple[LoadedProvider | None, ModelPool | None, Any | None, str | None]:
    """Resolve a target provider for either multi-plugin hosts or legacy test fakes."""
    loaded_map = getattr(current, "loaded_providers", None)
    if isinstance(loaded_map, dict) and hasattr(current, "get_provider") and hasattr(current, "resolve_provider"):
        if plugin_ref is not None:
            if model_ref:
                provider = current.get_provider(kind, plugin_ref, model_ref)
                if provider is None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"{kind.upper()} provider not loaded: {plugin_ref}/{model_ref}",
                    )
                return provider, provider.pool, provider.primary_model, provider.canonical_id
            try:
                provider = current.get_provider_by_plugin(kind, plugin_ref)
            except ProviderResolutionError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
            return provider, provider.pool, provider.primary_model, provider.canonical_id
        try:
            provider = current.resolve_provider(kind, model_ref)
        except ProviderResolutionError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        return provider, provider.pool, provider.primary_model, provider.canonical_id

    # Legacy FakeHost compatibility path
    fallback_model = getattr(current, f"{kind}_model", None)
    if fallback_model is None:
        raise HTTPException(status_code=503, detail=f"{kind.upper()} model is not available")
    configured_provider = settings.get(kind, {}).get("provider")
    requested = model_ref or configured_provider
    if plugin_ref is not None:
        if configured_provider and model_ref != configured_provider:
            raise HTTPException(status_code=404, detail=f"{kind.upper()} model not loaded: {plugin_ref}/{model_ref}")
    elif requested and configured_provider and requested != configured_provider:
        if not ("/" in requested and requested.split("/", 1)[1] == configured_provider):
            raise HTTPException(status_code=404, detail=f"{kind.upper()} model not loaded: {requested}")
    pools = getattr(current, "model_pools", {})
    pool = pools.get(kind) if isinstance(pools, dict) else None
    return None, pool, fallback_model, requested


def _acquire_inference_slot(
    current: PluginHost,
    kind: str,
    priority: Priority,
    fail_fast: bool,
    *,
    pool: ModelPool | None = None,
    fallback_model: Any | None = None,
) -> tuple[Any, Callable[[], None]]:
    """Acquire host-wide concurrency slot and modality/provider model instance atomically."""
    limiter = getattr(current, "request_limiter", None)
    if pool is None and fallback_model is None:
        pools = getattr(current, "model_pools", {})
        pool = pools.get(kind) if isinstance(pools, dict) else None

    acquired_limiter = False
    model: Any = None
    try:
        if limiter is not None:
            limiter.acquire(priority=priority, fail_fast=fail_fast)
            acquired_limiter = True

        if pool is None:
            model = fallback_model if fallback_model is not None else getattr(current, f"{kind}_model", None)
            if model is None:
                raise HTTPException(status_code=503, detail=f"{kind.upper()} model is not available")
        else:
            model = pool.acquire(priority=priority, fail_fast=fail_fast)
    except OverloadedError as exc:
        if acquired_limiter and limiter is not None:
            limiter.release()
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"Retry-After": "1"},
        ) from exc
    except Exception:
        if acquired_limiter and limiter is not None:
            limiter.release()
        raise

    released = False
    release_lock = threading.Lock()

    def release() -> None:
        nonlocal released
        with release_lock:
            if released:
                return
            released = True
        if pool is not None and model is not None:
            pool.release(model)
        if acquired_limiter and limiter is not None:
            limiter.release()

    return model, release


async def _wait_for_disconnect(
    request: Request,
    stop_event: asyncio.Event,
    poll_interval_s: float = 0.025,
) -> bool:
    """Wait until the client disconnects using Starlette's non-blocking disconnect check.

    Uses a cooperative stop_event rather than Task.cancel() so Starlette's internal
    anyio.CancelScope inside request.is_disconnected() never swallows cancellation.
    """
    while not stop_event.is_set():
        if await request.is_disconnected():
            return True
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=poll_interval_s)
        except asyncio.TimeoutError:
            pass
    return False


async def _acquire_inference_slot_async(
    request: Request,
    current: PluginHost,
    kind: str,
    priority: Priority,
    fail_fast: bool,
    *,
    pool: ModelPool | None = None,
    fallback_model: Any | None = None,
) -> tuple[Any, Callable[[], None]]:
    """Acquire host-wide slot and model instance asynchronously, cancelling immediately on client disconnect."""
    if await request.is_disconnected():
        raise HTTPException(status_code=499, detail="Client disconnected")

    limiter = getattr(current, "request_limiter", None)
    if pool is None and fallback_model is None:
        pools = getattr(current, "model_pools", {})
        pool = pools.get(kind) if isinstance(pools, dict) else None

    async def _do_acquire() -> tuple[Any, Callable[[], None]]:
        acquired_limiter = False
        model: Any = None
        try:
            if limiter is not None:
                if hasattr(limiter, "acquire_async"):
                    await limiter.acquire_async(priority=priority, fail_fast=fail_fast)
                else:
                    await anyio.to_thread.run_sync(
                        lambda: limiter.acquire(priority=priority, fail_fast=fail_fast)
                    )
                acquired_limiter = True

            if pool is None:
                model = fallback_model if fallback_model is not None else getattr(current, f"{kind}_model", None)
                if model is None:
                    raise HTTPException(status_code=503, detail=f"{kind.upper()} model is not available")
            elif hasattr(pool, "acquire_async"):
                model = await pool.acquire_async(priority=priority, fail_fast=fail_fast)
            else:
                model = await anyio.to_thread.run_sync(
                    lambda: pool.acquire(priority=priority, fail_fast=fail_fast)
                )
        except OverloadedError as exc:
            if acquired_limiter and limiter is not None:
                limiter.release()
            raise HTTPException(
                status_code=503,
                detail=str(exc),
                headers={"Retry-After": "1"},
            ) from exc
        except BaseException:
            if acquired_limiter and limiter is not None:
                limiter.release()
            raise

        released = False
        release_lock = threading.Lock()

        def release() -> None:
            nonlocal released
            with release_lock:
                if released:
                    return
                released = True
            if pool is not None and model is not None:
                pool.release(model)
            if acquired_limiter and limiter is not None:
                limiter.release()

        return model, release

    stop_watching = asyncio.Event()
    acquire_task = asyncio.create_task(_do_acquire())
    disconnect_task = asyncio.create_task(_wait_for_disconnect(request, stop_watching))
    try:
        done, _ = await asyncio.wait(
            {acquire_task, disconnect_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if disconnect_task in done and disconnect_task.result() and acquire_task not in done:
            acquire_task.cancel()
            try:
                _, release_fn = await acquire_task
                release_fn()
            except (asyncio.CancelledError, HTTPException):
                pass
            log("info", "event=queue_cancelled", f"path={request.url.path}", f"kind={kind}")
            raise HTTPException(status_code=499, detail="Client disconnected while queued")

        stop_watching.set()
        with contextlib.suppress(Exception):
            await disconnect_task

        model, release = acquire_task.result()
        if await request.is_disconnected():
            release()
            log("info", "event=queue_cancelled", f"path={request.url.path}", f"kind={kind}")
            raise HTTPException(status_code=499, detail="Client disconnected while queued")
        return model, release
    except BaseException:
        stop_watching.set()
        if not disconnect_task.done():
            with contextlib.suppress(Exception):
                await disconnect_task
        if not acquire_task.done():
            acquire_task.cancel()
            try:
                _, release_fn = await acquire_task
                release_fn()
            except (asyncio.CancelledError, Exception):
                pass
        raise


async def _acquire_slot_direct_async(
    current: PluginHost,
    kind: str,
    priority: Priority,
    fail_fast: bool,
    *,
    pool: ModelPool | None = None,
    fallback_model: Any | None = None,
) -> tuple[Any, Callable[[], None]]:
    """Acquire host-wide slot and model instance asynchronously without reading the HTTP request stream."""
    limiter = getattr(current, "request_limiter", None)
    if pool is None and fallback_model is None:
        pools = getattr(current, "model_pools", {})
        pool = pools.get(kind) if isinstance(pools, dict) else None

    acquired_limiter = False
    model: Any = None
    try:
        if limiter is not None:
            if hasattr(limiter, "acquire_async"):
                await limiter.acquire_async(priority=priority, fail_fast=fail_fast)
            else:
                await anyio.to_thread.run_sync(
                    lambda: limiter.acquire(priority=priority, fail_fast=fail_fast)
                )
            acquired_limiter = True

        if pool is None:
            model = fallback_model if fallback_model is not None else getattr(current, f"{kind}_model", None)
            if model is None:
                raise HTTPException(status_code=503, detail=f"{kind.upper()} model is not available")
        elif hasattr(pool, "acquire_async"):
            model = await pool.acquire_async(priority=priority, fail_fast=fail_fast)
        else:
            model = await anyio.to_thread.run_sync(
                lambda: pool.acquire(priority=priority, fail_fast=fail_fast)
            )
    except OverloadedError as exc:
        if acquired_limiter and limiter is not None:
            limiter.release()
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"Retry-After": "1"},
        ) from exc
    except BaseException:
        if acquired_limiter and limiter is not None:
            limiter.release()
        raise

    released = False
    release_lock = threading.Lock()

    def release() -> None:
        nonlocal released
        with release_lock:
            if released:
                return
            released = True
        if pool is not None and model is not None:
            pool.release(model)
        if acquired_limiter and limiter is not None:
            limiter.release()

    return model, release


def _transcribe(
    audio: Any,
    language: str | None,
    prompt: str | None,
    model: Any | None = None,
    extra_options: dict[str, Any] | None = None,
) -> str:
    resolved_model = model or _host().stt_model
    return transcribe_audio(
        resolved_model,
        audio,
        language=language,
        prompt=prompt,
        extra_options=extra_options,
    )


def _start_speech_iterator(
    model: Any,
    text: str,
    voice: str,
    speed: float,
    voice_settings: dict[str, Any] | None = None,
) -> Iterator[bytes]:
    if voice_settings is not None and hasattr(model, "synthesize_with_settings"):
        stream = model.synthesize_with_settings(text, voice_settings)
    else:
        stream = model.synthesize(text, voice)
    return iter(adjust_pcm_speed(stream, speed))


async def _stream_audio(
    request: Request,
    model: Any,
    text: str,
    voice: str,
    speed: float,
    include_wav_header: bool,
    release_slot: Callable[[], None],
    voice_settings: dict[str, Any] | None = None,
) -> Any:
    iterator: Iterator[bytes] | None = None
    loop = asyncio.get_running_loop()
    # Generators may hold thread-owned locks across yields. Keep creation,
    # every next(), and close() for this response on the same worker thread.
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-stream") as executor:
            try:
                iterator = await loop.run_in_executor(
                    executor,
                    _start_speech_iterator,
                    model,
                    text,
                    voice,
                    speed,
                    voice_settings,
                )
                if include_wav_header:
                    from .audio import wav_stream_header

                    yield wav_stream_header()

                while True:
                    if await request.is_disconnected():
                        break

                    has_chunk, chunk = await loop.run_in_executor(executor, _next_chunk, iterator)
                    if not has_chunk:
                        break
                    if chunk:
                        yield chunk
            finally:
                close = getattr(iterator, "close", None) if iterator is not None else None
                if close is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(loop.run_in_executor(executor, close))
    finally:
        release_slot()


def _resolve_tts_voice_and_settings(
    provider: LoadedProvider | None,
    *,
    request_voice_settings: dict[str, Any] | None,
    explicit_voice: str | None,
    response_format: Literal["wav", "pcm"] | None,
    uploaded_files: dict[str, PluginFile] | None = None,
) -> tuple[str, dict[str, Any] | None, str]:
    configured_tts = settings.get("tts", {})
    if provider is not None:
        vs_cfg = provider.provider_config.get("voice_settings")
        vs_defaults = vs_cfg.get("defaults", {}) if isinstance(vs_cfg, dict) and isinstance(vs_cfg.get("defaults"), dict) else {}
        if provider.provider_config.get("voice") and "voice" not in vs_defaults:
            vs_defaults = {**vs_defaults, "voice": provider.provider_config["voice"]}
        try:
            resolved_settings = resolve_effective_voice_settings(
                raw_grids=provider.raw_voice_settings_config,
                filtered_grids=provider.filtered_voice_settings_config,
                plugin_settings=provider.plugin_settings,
                provider_defaults=vs_defaults,
                request_voice_settings=request_voice_settings,
                explicit_voice=explicit_voice,
                blocked_keys=provider.blocked_voice_settings,
                explicitly_denied=provider.explicitly_denied_voice_settings,
                allowed_keys=provider.allowed_voice_settings,
                exposed_files=provider.exposed_file_policies,
                uploaded_files=uploaded_files,
            )
        except VoiceSettingsValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        voice = str(resolved_settings.get("voice") or "")
        if not voice and not provider.raw_voice_settings_config:
            raise HTTPException(status_code=422, detail="TTS voice must be specified in the request or settings")
        resolved_format = response_format or str(
            provider.provider_config.get("response_format") or configured_tts.get("response_format") or "wav"
        )
        return voice, resolved_settings, resolved_format

    # Legacy FakeHost path
    global_blocked = DEFAULT_BLOCKED_VOICE_SETTINGS | frozenset(
        str(k) for k in (settings.get("blocked_voice_settings") or [])
    )
    resolved_settings = None
    if request_voice_settings is not None or uploaded_files:
        try:
            resolved_settings = resolve_effective_voice_settings(
                raw_grids=[],
                filtered_grids=[],
                plugin_settings={},
                provider_defaults={"voice": configured_tts["voice"]} if configured_tts.get("voice") else {},
                request_voice_settings=request_voice_settings,
                explicit_voice=explicit_voice,
                blocked_keys=global_blocked,
                uploaded_files=uploaded_files,
            )
        except VoiceSettingsValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        voice = str(resolved_settings.get("voice") or "")
    else:
        voice = explicit_voice or str(configured_tts.get("voice") or "")

    if not voice:
        raise HTTPException(status_code=422, detail="TTS voice must be specified in the request or settings")
    resolved_format = response_format or str(configured_tts.get("response_format") or "wav")
    return voice, resolved_settings, resolved_format


async def _execute_tts(
    request: Request,
    current: PluginHost,
    *,
    provider: LoadedProvider | None,
    pool: ModelPool | None,
    fallback_model: Any | None,
    provider_id_header: str | None,
    text: str,
    request_voice_settings: dict[str, Any] | None,
    explicit_voice: str | None,
    response_format: Literal["wav", "pcm"] | None,
    speed: float | None,
    uploaded_files: dict[str, PluginFile] | None = None,
) -> StreamingResponse:
    voice, resolved_voice_settings, resolved_format = _resolve_tts_voice_and_settings(
        provider,
        request_voice_settings=request_voice_settings,
        explicit_voice=explicit_voice,
        response_format=response_format,
        uploaded_files=uploaded_files,
    )

    priority, fail_fast = parse_priority_headers(request.headers)
    tts_model, release_slot = await _acquire_inference_slot_async(
        request,
        current,
        "tts",
        priority,
        fail_fast,
        pool=pool,
        fallback_model=fallback_model,
    )
    try:
        include_wav_header = resolved_format != "pcm"
        media_type = "audio/pcm" if resolved_format == "pcm" else "audio/wav"
        headers = {
            "X-Audio-Sample-Rate": "24000",
            "X-Audio-Channels": "1",
            "X-Audio-Sample-Width": "2",
        }
        if provider_id_header:
            headers["X-Provider-ID"] = provider_id_header
        return StreamingResponse(
            _stream_audio(
                request,
                tts_model,
                text,
                voice,
                speed or 1.0,
                include_wav_header,
                release_slot,
                voice_settings=resolved_voice_settings,
            ),
            media_type=media_type,
            headers=headers,
        )
    except Exception as exc:
        release_slot()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _host() -> PluginHost:
    if host is None:
        raise HTTPException(status_code=503, detail="Plugin host is not initialized")
    return host


@app.get("/health")
def health() -> dict[str, Any]:
    current = _host()
    configured_models = {
        "stt": settings.get("stt", {}).get("provider"),
        "tts": settings.get("tts", {}).get("provider"),
        "embedding": settings.get("embedding", {}).get("provider"),
    }
    ready = all(
        getattr(current, f"{kind}_model") is not None
        for kind, provider in configured_models.items()
        if provider
    )
    limiter = getattr(current, "request_limiter", None)
    loaded_map = getattr(current, "loaded_providers", {})
    loaded_summary = (
        {
            prov.canonical_id: {
                "kind": prov.kind,
                "plugin": prov.plugin_slug,
                "model": prov.provider_id,
                "concurrency": prov.pool.size,
                **(
                    {
                        "streaming": True,
                        "native_streaming": is_streaming_stt_model(prov.primary_model),
                    }
                    if prov.kind == "stt"
                    else {}
                ),
            }
            for prov in loaded_map.values()
        }
        if isinstance(loaded_map, dict)
        else {}
    )
    return {
        "status": "ok" if ready else "degraded",
        "plugins": [loaded.manifest.__dict__ for loaded in current.plugins],
        "providers": current.model_list(),
        "loaded_providers": loaded_summary,
        "failed_plugins": current.failed_plugins,
        "stt_ready": current.stt_model is not None,
        "tts_ready": current.tts_model is not None,
        "embedding_ready": current.embedding_model is not None,
        "max_concurrent_requests": limiter.limit if limiter is not None else None,
        "max_stt_audio_sec": settings.get("max_stt_audio_sec"),
        "active_requests": limiter.active if limiter is not None else 0,
        "waiting_requests": limiter.waiting if limiter is not None else 0,
        "model_concurrency": {
            kind: pool.size if pool is not None else 0
            for kind, pool in getattr(current, "model_pools", {}).items()
        },
    }


# ---------------------------------------------------------------------------
# Custom COVAS Plugin Host API (`/api/v1/...`, modality-first, auth required)
# ---------------------------------------------------------------------------


@app.get("/api/v1/catalog")
def get_catalog(auth: Any = Depends(verify_request)) -> dict[str, Any]:
    current = _host()
    if hasattr(current, "catalog"):
        return current.catalog()
    return {"defaults": {}, "providers": []}


@app.get("/api/v1/{kind}/{plugin}/schema")
def get_plugin_schema(
    kind: str,
    plugin: str,
    auth: Any = Depends(verify_request),
) -> dict[str, Any]:
    normalized_kind = "embedding" if kind == "embeddings" else kind
    if normalized_kind not in SUPPORTED_KINDS:
        raise HTTPException(status_code=404, detail=f"Unknown modality: {kind}")
    current = _host()
    provider, _, _, _ = _resolve_target(current, normalized_kind, plugin_ref=plugin)
    if provider is None:
        raise HTTPException(status_code=404, detail=f"{normalized_kind.upper()} provider schema unavailable: {plugin}")
    return provider.catalog_entry()


@app.get("/api/v1/{kind}/{plugin}/{model}/schema")
def get_provider_schema(
    kind: str,
    plugin: str,
    model: str,
    auth: Any = Depends(verify_request),
) -> dict[str, Any]:
    normalized_kind = "embedding" if kind == "embeddings" else kind
    if normalized_kind not in SUPPORTED_KINDS:
        raise HTTPException(status_code=404, detail=f"Unknown modality: {kind}")
    current = _host()
    provider, _, _, _ = _resolve_target(current, normalized_kind, plugin_ref=plugin, model_ref=model)
    if provider is None:
        raise HTTPException(status_code=404, detail=f"{normalized_kind.upper()} provider schema unavailable: {plugin}/{model}")
    return provider.catalog_entry()


async def _parse_custom_speech_request(
    request: Request,
    provider: LoadedProvider | None,
) -> tuple[CustomSpeechRequest, dict[str, PluginFile]]:
    content_type = (request.headers.get("content-type") or "").lower()
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        payload_data: dict[str, Any] = {}
        raw_payload = form.get("payload")
        if isinstance(raw_payload, str) and raw_payload.strip():
            try:
                parsed_payload = json.loads(raw_payload)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="Multipart 'payload' field must be valid JSON") from exc
            if not isinstance(parsed_payload, dict):
                raise HTTPException(status_code=422, detail="Multipart 'payload' field must be a JSON object")
            payload_data.update(parsed_payload)

        if "text" not in payload_data and isinstance(form.get("text"), str):
            payload_data["text"] = form.get("text")
        if "response_format" not in payload_data and isinstance(form.get("response_format"), str):
            payload_data["response_format"] = form.get("response_format")
        if "speed" not in payload_data and isinstance(form.get("speed"), str) and str(form.get("speed")).strip():
            try:
                payload_data["speed"] = float(str(form.get("speed")))
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="Multipart 'speed' field must be a number") from exc
        raw_vs = form.get("voice_settings")
        if isinstance(raw_vs, str) and raw_vs.strip():
            try:
                parsed_vs = json.loads(raw_vs)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="Multipart 'voice_settings' field must be valid JSON") from exc
            if not isinstance(parsed_vs, dict):
                raise HTTPException(status_code=422, detail="Multipart 'voice_settings' field must be a JSON object")
            existing_vs = payload_data.get("voice_settings")
            payload_data["voice_settings"] = {**(existing_vs if isinstance(existing_vs, dict) else {}), **parsed_vs}

        try:
            speech_request = CustomSpeechRequest.model_validate(payload_data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc

        filtered_fields = (
            editable_voice_fields(provider.filtered_voice_settings_config)
            if provider is not None
            else {}
        )
        uploaded_files: dict[str, PluginFile] = {}
        for field_name, item in form.multi_items():
            if not isinstance(item, StarletteUploadFile):
                continue
            max_bytes = DEFAULT_MAX_REMOTE_FILE_BYTES
            field_def = filtered_fields.get(field_name)
            if isinstance(field_def, dict) and isinstance(field_def.get("max_size_bytes"), int):
                max_bytes = min(max_bytes, int(field_def["max_size_bytes"]))
            raw_bytes = await item.read(max_bytes + 1)
            if len(raw_bytes) > max_bytes:
                raise HTTPException(
                    status_code=422,
                    detail=f"File setting '{field_name}' exceeds maximum size ({max_bytes} bytes)",
                )
            try:
                uploaded_files[field_name] = PluginFile.from_bytes(
                    raw_bytes,
                    name=item.filename or field_name,
                    mime_type=item.content_type,
                )
            except FileValidationError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return speech_request, uploaded_files

    try:
        raw_json = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Invalid JSON request body") from exc
    try:
        speech_request = CustomSpeechRequest.model_validate(raw_json)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    return speech_request, {}


@app.post("/api/v1/tts/{plugin}")
async def custom_create_speech_by_plugin(
    plugin: str,
    request: Request,
    auth: Any = Depends(verify_request),
) -> StreamingResponse:
    current = _host()
    provider, pool, fallback_model, canonical_id = _resolve_target(current, "tts", plugin_ref=plugin)
    speech_request, uploaded_files = await _parse_custom_speech_request(request, provider)
    return await _execute_tts(
        request,
        current,
        provider=provider,
        pool=pool,
        fallback_model=fallback_model,
        provider_id_header=canonical_id,
        text=speech_request.text,
        request_voice_settings=speech_request.voice_settings,
        explicit_voice=None,
        response_format=speech_request.response_format,
        speed=speech_request.speed,
        uploaded_files=uploaded_files or None,
    )


@app.post("/api/v1/tts/{plugin}/{model}")
async def custom_create_speech(
    plugin: str,
    model: str,
    request: Request,
    auth: Any = Depends(verify_request),
) -> StreamingResponse:
    current = _host()
    provider, pool, fallback_model, canonical_id = _resolve_target(
        current, "tts", plugin_ref=plugin, model_ref=model
    )
    speech_request, uploaded_files = await _parse_custom_speech_request(request, provider)
    return await _execute_tts(
        request,
        current,
        provider=provider,
        pool=pool,
        fallback_model=fallback_model,
        provider_id_header=canonical_id,
        text=speech_request.text,
        request_voice_settings=speech_request.voice_settings,
        explicit_voice=None,
        response_format=speech_request.response_format,
        speed=speech_request.speed,
        uploaded_files=uploaded_files or None,
    )


def _parse_stt_settings_json(raw_settings: str | None) -> dict[str, Any] | None:
    if raw_settings is None or not raw_settings.strip():
        return None
    try:
        parsed = json.loads(raw_settings)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="STT 'settings' parameter must be valid JSON") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=422, detail="STT 'settings' parameter must be a JSON object")
    return parsed


def _prevalidate_stt_stream_options(
    model: Any | None,
    *,
    language: str | None,
    prompt: str | None,
    extra_options: dict[str, Any] | None,
) -> None:
    if model is None:
        return
    target = model.create_stream if is_streaming_stt_model(model) else model.transcribe
    validate_stt_options(
        target,
        language=language,
        prompt=prompt,
        extra_options=extra_options,
    )


async def _execute_http_stream_stt(
    *,
    plugin: str | None,
    model: str | None,
    request: Request,
    sample_rate: int,
    channels: int,
    sample_width: int,
    language: str | None,
    prompt: str | None,
    stt_settings: str | None,
) -> Response:
    current = _host()
    provider, pool, fallback_model, canonical_id = _resolve_target(
        current, "stt", plugin_ref=plugin, model_ref=model
    )
    extra_options = _parse_stt_settings_json(stt_settings)
    normalizer = PCMStreamNormalizer(
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
    )
    preview_model = provider.primary_model if provider is not None else fallback_model
    _prevalidate_stt_stream_options(
        preview_model,
        language=language,
        prompt=prompt,
        extra_options=extra_options,
    )

    priority, fail_fast = parse_priority_headers(request.headers)

    eof_sentinel = object()
    chunk_queue: asyncio.Queue[Any] = asyncio.Queue()
    abort_event = asyncio.Event()
    abort_error: BaseException | None = None

    async def _read_request_stream() -> None:
        nonlocal abort_error
        try:
            async for chunk in request.stream():
                if not chunk:
                    continue
                aligned = normalizer.push(chunk)
                _enforce_max_stt_audio_duration(normalizer.duration_sec)
                if aligned:
                    await chunk_queue.put(aligned)
            await chunk_queue.put(eof_sentinel)
        except ClientDisconnect:
            abort_error = HTTPException(status_code=499, detail="Client disconnected")
            abort_event.set()
            await chunk_queue.put(abort_error)
        except BaseException as exc:
            abort_error = exc
            abort_event.set()
            await chunk_queue.put(exc)

    reader_task = asyncio.create_task(_read_request_stream())
    acquire_task = asyncio.create_task(
        _acquire_slot_direct_async(
            current,
            "stt",
            priority,
            fail_fast,
            pool=pool,
            fallback_model=fallback_model,
        )
    )
    abort_wait_task = asyncio.create_task(abort_event.wait())
    stt_model: Any = None
    release_slot: Callable[[], None] | None = None
    try:
        done, _ = await asyncio.wait(
            {acquire_task, abort_wait_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if abort_wait_task in done and acquire_task not in done:
            acquire_task.cancel()
            try:
                _, late_release = await acquire_task
                late_release()
            except (asyncio.CancelledError, Exception):
                pass
            if isinstance(abort_error, HTTPException) and abort_error.status_code == 499:
                log("info", "event=queue_cancelled", f"path={request.url.path}", "kind=stt")
            if abort_error is not None:
                raise abort_error
            raise HTTPException(status_code=499, detail="Client disconnected while queued")

        abort_wait_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await abort_wait_task

        stt_model, release_slot = acquire_task.result()

        loop = asyncio.get_running_loop()
        stream: Any = None
        stream_mode = "buffered"
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt-stream") as executor:
            try:
                stream, stream_mode = await loop.run_in_executor(
                    executor,
                    lambda: open_stt_stream(
                        stt_model,
                        language=language,
                        prompt=prompt,
                        extra_options=extra_options,
                    ),
                )
                while True:
                    item = await chunk_queue.get()
                    if item is eof_sentinel:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    if item:
                        await loop.run_in_executor(executor, stream.accept_audio, item)

                text = await loop.run_in_executor(executor, stream.finish)
            finally:
                if stream is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(loop.run_in_executor(executor, close_stt_stream, stream))
                    stream = None
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if not abort_wait_task.done():
            abort_wait_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await abort_wait_task
        if not acquire_task.done():
            acquire_task.cancel()
            try:
                _, late_release = await acquire_task
                late_release()
            except (asyncio.CancelledError, Exception):
                pass
        if not reader_task.done():
            reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await reader_task
        if release_slot is not None:
            release_slot()

    duration_sec = normalizer.duration_sec
    provider_label = canonical_id or (f"{plugin}/{model}" if plugin and model else plugin or model or "default")
    payload: dict[str, Any] = {
        "text": text,
        "provider": provider_label,
        "streaming": True,
        "mode": stream_mode,
        "audio_duration_sec": duration_sec,
    }
    headers: dict[str, str] = {
        "X-Audio-Duration-Sec": str(duration_sec),
        "X-STT-Streaming": stream_mode,
    }
    if canonical_id:
        headers["X-Provider-ID"] = canonical_id
    return JSONResponse(payload, headers=headers)


async def _execute_ws_stt(
    *,
    websocket: WebSocket,
    plugin: str | None,
    model: str | None,
) -> None:
    started_at = time.perf_counter()
    request_id = uuid4().hex

    # Reject unauthenticated or rate-limited WebSocket connections before upgrading.
    try:
        verify_websocket_request(websocket)
    except HTTPException as exc:
        log(
            "info",
            "event=ws_stt_rejected",
            f"request_id={request_id}",
            f"path={websocket.url.path}",
            f"status={exc.status_code}",
        )
        await websocket.close(code=1008)
        return

    async def _fail_after_accept(status_code: int, detail: str, close_code: int | None = None) -> None:
        code = close_code if close_code is not None else min(4999, 4000 + status_code)
        await websocket.accept()
        with contextlib.suppress(Exception):
            await websocket.send_json({"type": "error", "status_code": status_code, "detail": detail})
        with contextlib.suppress(Exception):
            await websocket.close(code=code)

    qp = websocket.query_params
    try:
        sample_rate = int(qp.get("sample_rate", str(STT_STREAM_SAMPLE_RATE)))
        channels = int(qp.get("channels", str(STT_STREAM_CHANNELS)))
        sample_width = int(qp.get("sample_width", str(STT_STREAM_SAMPLE_WIDTH)))
    except ValueError:
        await _fail_after_accept(422, "sample_rate, channels, and sample_width must be integers")
        return

    language = qp.get("language")
    prompt = qp.get("prompt")
    stt_settings = qp.get("settings")
    if plugin is None and model is None:
        model = qp.get("model")

    try:
        current = _host()
        provider, pool, fallback_model, canonical_id = _resolve_target(
            current, "stt", plugin_ref=plugin, model_ref=model
        )
        extra_options = _parse_stt_settings_json(stt_settings)
        normalizer = PCMStreamNormalizer(
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
        )
        preview_model = provider.primary_model if provider is not None else fallback_model
        _prevalidate_stt_stream_options(
            preview_model,
            language=language,
            prompt=prompt,
            extra_options=extra_options,
        )
        priority, fail_fast = parse_priority_headers(websocket.headers)
        stt_model, release_slot = await _acquire_slot_direct_async(
            current,
            "stt",
            priority,
            fail_fast,
            pool=pool,
            fallback_model=fallback_model,
        )
    except HTTPException as exc:
        await _fail_after_accept(exc.status_code, str(exc.detail))
        return

    provider_label = canonical_id or (f"{plugin}/{model}" if plugin and model else plugin or model or "default")
    outcome = "completed"
    try:
        await websocket.accept()
        loop = asyncio.get_running_loop()
        stream: Any = None
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt-ws-stream") as executor:
            try:
                stream, stream_mode = await loop.run_in_executor(
                    executor,
                    lambda: open_stt_stream(
                        stt_model,
                        language=language,
                        prompt=prompt,
                        extra_options=extra_options,
                    ),
                )
                log(
                    "info",
                    "event=ws_stt_started",
                    f"request_id={request_id}",
                    f"path={websocket.url.path}",
                    f"provider={provider_label}",
                    f"mode={stream_mode}",
                )
                await websocket.send_json(
                    {
                        "type": "ready",
                        "provider": provider_label,
                        "streaming": True,
                        "mode": stream_mode,
                        "audio": {
                            "sample_rate": STT_STREAM_SAMPLE_RATE,
                            "channels": STT_STREAM_CHANNELS,
                            "sample_width": STT_STREAM_SAMPLE_WIDTH,
                            "encoding": "pcm_s16le",
                        },
                    }
                )

                while True:
                    message = await websocket.receive()
                    msg_type = message.get("type")
                    if msg_type == "websocket.disconnect":
                        outcome = "disconnected"
                        break

                    chunk = message.get("bytes")
                    if chunk is not None:
                        if not chunk:
                            continue
                        aligned = normalizer.push(chunk)
                        try:
                            _enforce_max_stt_audio_duration(normalizer.duration_sec)
                        except HTTPException as exc:
                            outcome = "rejected_413"
                            await websocket.send_json(
                                {"type": "error", "status_code": exc.status_code, "detail": str(exc.detail)}
                            )
                            await websocket.close(code=1009)
                            break
                        if aligned:
                            await loop.run_in_executor(executor, stream.accept_audio, aligned)
                        continue

                    text_frame = message.get("text")
                    if text_frame is not None:
                        try:
                            control = json.loads(text_frame)
                        except ValueError:
                            outcome = "invalid_control"
                            await websocket.send_json(
                                {"type": "error", "status_code": 422, "detail": "Control frame must be valid JSON"}
                            )
                            await websocket.close(code=4422)
                            break
                        ctrl_type = control.get("type") if isinstance(control, dict) else None
                        if ctrl_type in {"finish", "end", "eof"}:
                            text = await loop.run_in_executor(executor, stream.finish)
                            await websocket.send_json(
                                {
                                    "type": "result",
                                    "text": text,
                                    "provider": provider_label,
                                    "streaming": True,
                                    "mode": stream_mode,
                                    "audio_duration_sec": normalizer.duration_sec,
                                }
                            )
                            await websocket.close(code=1000)
                            break
                        if ctrl_type == "cancel":
                            outcome = "cancelled"
                            await websocket.close(code=1000)
                            break
                        outcome = "invalid_control"
                        await websocket.send_json(
                            {
                                "type": "error",
                                "status_code": 422,
                                "detail": f"Unsupported control message type: {ctrl_type!r}",
                            }
                        )
                        await websocket.close(code=4422)
                        break
            except Exception as exc:
                outcome = f"error:{type(exc).__name__}"
                with contextlib.suppress(Exception):
                    await websocket.send_json({"type": "error", "status_code": 500, "detail": str(exc)})
                with contextlib.suppress(Exception):
                    await websocket.close(code=1011)
            finally:
                if stream is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(loop.run_in_executor(executor, close_stt_stream, stream))
                    stream = None
    finally:
        release_slot()
        log(
            "info",
            "event=ws_stt_completed",
            f"request_id={request_id}",
            f"path={websocket.url.path}",
            f"provider={provider_label}",
            f"duration_ms={_elapsed_ms(started_at):.1f}",
            f"audio_duration_sec={normalizer.duration_sec}",
            f"outcome={outcome}",
        )


async def _execute_custom_stt(
    *,
    plugin: str,
    model: str | None,
    request: Request,
    file: UploadFile,
    language: str | None,
    prompt: str | None,
    stt_settings: str | None,
) -> Response:
    current = _host()
    _, pool, fallback_model, canonical_id = _resolve_target(
        current, "stt", plugin_ref=plugin, model_ref=model
    )

    extra_options = _parse_stt_settings_json(stt_settings)

    priority, fail_fast = parse_priority_headers(request.headers)
    data = await file.read()
    try:
        audio = decode_upload_to_audio_data(data, file.filename)
        duration_sec = _audio_duration_sec(audio)
        _enforce_max_stt_audio_duration(duration_sec)
        stt_model, release_slot = await _acquire_inference_slot_async(
            request,
            current,
            "stt",
            priority,
            fail_fast,
            pool=pool,
            fallback_model=fallback_model,
        )
        try:
            text = await anyio.to_thread.run_sync(_transcribe, audio, language, prompt, stt_model, extra_options)
        finally:
            release_slot()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    payload: dict[str, Any] = {
        "text": text,
        "provider": canonical_id or (f"{plugin}/{model}" if model else plugin),
    }
    headers: dict[str, str] = {}
    if canonical_id:
        headers["X-Provider-ID"] = canonical_id
    if duration_sec is not None:
        payload["audio_duration_sec"] = duration_sec
        headers["X-Audio-Duration-Sec"] = str(duration_sec)
    return JSONResponse(payload, headers=headers)


@app.post("/api/v1/stt/{plugin}/stream")
async def custom_stream_transcription_by_plugin(
    plugin: str,
    request: Request,
    sample_rate: int = Query(default=STT_STREAM_SAMPLE_RATE),
    channels: int = Query(default=STT_STREAM_CHANNELS),
    sample_width: int = Query(default=STT_STREAM_SAMPLE_WIDTH),
    language: str | None = Query(default=None),
    prompt: str | None = Query(default=None),
    stt_settings: str | None = Query(default=None, alias="settings"),
    auth: Any = Depends(verify_request),
) -> Response:
    return await _execute_http_stream_stt(
        plugin=plugin,
        model=None,
        request=request,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        language=language,
        prompt=prompt,
        stt_settings=stt_settings,
    )


@app.post("/api/v1/stt/{plugin}/{model}/stream")
async def custom_stream_transcription(
    plugin: str,
    model: str,
    request: Request,
    sample_rate: int = Query(default=STT_STREAM_SAMPLE_RATE),
    channels: int = Query(default=STT_STREAM_CHANNELS),
    sample_width: int = Query(default=STT_STREAM_SAMPLE_WIDTH),
    language: str | None = Query(default=None),
    prompt: str | None = Query(default=None),
    stt_settings: str | None = Query(default=None, alias="settings"),
    auth: Any = Depends(verify_request),
) -> Response:
    return await _execute_http_stream_stt(
        plugin=plugin,
        model=model,
        request=request,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        language=language,
        prompt=prompt,
        stt_settings=stt_settings,
    )


@app.websocket("/api/v1/stt/{plugin}/stream")
async def custom_ws_transcription_by_plugin(
    websocket: WebSocket,
    plugin: str,
) -> None:
    await _execute_ws_stt(websocket=websocket, plugin=plugin, model=None)


@app.websocket("/api/v1/stt/{plugin}/{model}/stream")
async def custom_ws_transcription(
    websocket: WebSocket,
    plugin: str,
    model: str,
) -> None:
    await _execute_ws_stt(websocket=websocket, plugin=plugin, model=model)


@app.post("/api/v1/stt/{plugin}")
async def custom_create_transcription_by_plugin(
    plugin: str,
    request: Request,
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    prompt: str | None = Form(default=None),
    stt_settings: str | None = Form(default=None, alias="settings"),
    auth: Any = Depends(verify_request),
) -> Response:
    return await _execute_custom_stt(
        plugin=plugin,
        model=None,
        request=request,
        file=file,
        language=language,
        prompt=prompt,
        stt_settings=stt_settings,
    )


@app.post("/api/v1/stt/{plugin}/{model}")
async def custom_create_transcription(
    plugin: str,
    model: str,
    request: Request,
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    prompt: str | None = Form(default=None),
    stt_settings: str | None = Form(default=None, alias="settings"),
    auth: Any = Depends(verify_request),
) -> Response:
    return await _execute_custom_stt(
        plugin=plugin,
        model=model,
        request=request,
        file=file,
        language=language,
        prompt=prompt,
        stt_settings=stt_settings,
    )


async def _execute_custom_embeddings(
    *,
    plugin: str,
    model: str | None,
    http_request: Request,
    request: CustomEmbeddingsRequest,
) -> dict[str, Any]:
    current = _host()
    provider, pool, fallback_model, canonical_id = _resolve_target(
        current, "embedding", plugin_ref=plugin, model_ref=model
    )
    priority, fail_fast = parse_priority_headers(http_request.headers)
    inputs = request.input if isinstance(request.input, list) else [request.input]

    def _run_embeddings(embedding_model: Any) -> tuple[str | None, list[list[float]]]:
        vectors: list[list[float]] = []
        resolved_model = model or (provider.provider_id if provider else plugin)
        for input_text in inputs:
            resolved_model, embedding = embedding_model.create_embedding(input_text)
            vectors.append(_finite_embedding(embedding))
        return resolved_model, vectors

    embedding_model, release_slot = await _acquire_inference_slot_async(
        http_request,
        current,
        "embedding",
        priority,
        fail_fast,
        pool=pool,
        fallback_model=fallback_model,
    )
    try:
        model_name, vectors = await anyio.to_thread.run_sync(_run_embeddings, embedding_model)
    finally:
        release_slot()

    return {
        "provider": canonical_id or (f"{plugin}/{model}" if model else plugin),
        "model": model_name,
        "dimensions": len(vectors[0]) if vectors else 0,
        "embeddings": vectors,
    }


@app.post("/api/v1/embeddings/{plugin}")
async def custom_create_embeddings_by_plugin(
    plugin: str,
    http_request: Request,
    request: CustomEmbeddingsRequest,
    auth: Any = Depends(verify_request),
) -> dict[str, Any]:
    return await _execute_custom_embeddings(
        plugin=plugin,
        model=None,
        http_request=http_request,
        request=request,
    )


@app.post("/api/v1/embeddings/{plugin}/{model}")
async def custom_create_embeddings(
    plugin: str,
    model: str,
    http_request: Request,
    request: CustomEmbeddingsRequest,
    auth: Any = Depends(verify_request),
) -> dict[str, Any]:
    return await _execute_custom_embeddings(
        plugin=plugin,
        model=model,
        http_request=http_request,
        request=request,
    )


# ---------------------------------------------------------------------------
# OpenAI-Compatible Fallback API (`/v1/...`, best-effort `<plugin>/<model>`)
# ---------------------------------------------------------------------------


@app.get("/v1/models")
def list_models(auth: Any = Depends(verify_request)) -> dict[str, Any]:
    return {"object": "list", "data": _host().model_list()}


@app.post("/v1/audio/transcriptions/stream")
async def create_streaming_transcription(
    request: Request,
    model: str | None = Query(default=None),
    sample_rate: int = Query(default=STT_STREAM_SAMPLE_RATE),
    channels: int = Query(default=STT_STREAM_CHANNELS),
    sample_width: int = Query(default=STT_STREAM_SAMPLE_WIDTH),
    language: str | None = Query(default=None),
    prompt: str | None = Query(default=None),
    stt_settings: str | None = Query(default=None, alias="settings"),
    auth: Any = Depends(verify_request),
) -> Response:
    return await _execute_http_stream_stt(
        plugin=None,
        model=model,
        request=request,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        language=language,
        prompt=prompt,
        stt_settings=stt_settings,
    )


@app.websocket("/v1/audio/transcriptions/stream")
async def create_ws_transcription(websocket: WebSocket) -> None:
    await _execute_ws_stt(websocket=websocket, plugin=None, model=None)


@app.post("/v1/audio/transcriptions")
async def create_transcription(
    request: Request,
    file: UploadFile = File(...),
    model: str | None = Form(default=None),
    language: str | None = Form(default=None),
    prompt: str | None = Form(default=None),
    response_format: Literal["json", "text"] = Form(default="json"),
    auth: Any = Depends(verify_request),
) -> Response:
    current = _host()
    _, pool, fallback_model, canonical_id = _resolve_target(current, "stt", model_ref=model)

    priority, fail_fast = parse_priority_headers(request.headers)
    data = await file.read()
    try:
        audio = decode_upload_to_audio_data(data, file.filename)
        duration_sec = _audio_duration_sec(audio)
        _enforce_max_stt_audio_duration(duration_sec)
        stt_model, release_slot = await _acquire_inference_slot_async(
            request,
            current,
            "stt",
            priority,
            fail_fast,
            pool=pool,
            fallback_model=fallback_model,
        )
        try:
            text = await anyio.to_thread.run_sync(_transcribe, audio, language, prompt, stt_model)
        finally:
            release_slot()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    headers: dict[str, str] = {}
    if canonical_id:
        headers["X-Provider-ID"] = canonical_id
    if duration_sec is not None:
        headers["X-Audio-Duration-Sec"] = str(duration_sec)
    if response_format == "text":
        return PlainTextResponse(text, headers=headers)
    return JSONResponse({"text": text}, headers=headers)


@app.post("/v1/audio/speech")
async def create_speech(
    request: Request,
    speech_request: SpeechRequest,
    auth: Any = Depends(verify_request),
) -> StreamingResponse:
    current = _host()
    provider, pool, fallback_model, canonical_id = _resolve_target(current, "tts", model_ref=speech_request.model)
    return await _execute_tts(
        request,
        current,
        provider=provider,
        pool=pool,
        fallback_model=fallback_model,
        provider_id_header=canonical_id,
        text=speech_request.input,
        request_voice_settings=speech_request.voice_settings,
        explicit_voice=speech_request.voice,
        response_format=speech_request.response_format,
        speed=speech_request.speed,
    )


@app.post("/v1/embeddings")
async def create_embeddings(
    http_request: Request,
    request: EmbeddingsRequest,
    auth: Any = Depends(verify_request),
) -> dict[str, Any]:
    current = _host()
    _, pool, fallback_model, canonical_id = _resolve_target(current, "embedding", model_ref=request.model)

    priority, fail_fast = parse_priority_headers(http_request.headers)
    inputs = request.input if isinstance(request.input, list) else [request.input]

    def _run_embeddings(embedding_model: Any) -> tuple[str | None, list[dict[str, Any]]]:
        items: list[dict[str, Any]] = []
        resolved_model = request.model or canonical_id
        for index, input_text in enumerate(inputs):
            resolved_model, embedding = embedding_model.create_embedding(input_text)
            items.append(
                {
                    "object": "embedding",
                    "embedding": _finite_embedding(embedding),
                    "index": index,
                }
            )
        return resolved_model, items

    embedding_model, release_slot = await _acquire_inference_slot_async(
        http_request,
        current,
        "embedding",
        priority,
        fail_fast,
        pool=pool,
        fallback_model=fallback_model,
    )
    try:
        model_name, data = await anyio.to_thread.run_sync(_run_embeddings, embedding_model)
    finally:
        release_slot()

    return {
        "object": "list",
        "data": data,
        "model": model_name,
        "usage": {
            "prompt_tokens": 0,
            "total_tokens": 0,
        },
    }
