from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Literal

import contextlib
import inspect
import math
import threading
import time
from uuid import uuid4
from collections.abc import Iterable, Iterator

import anyio
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.datastructures import MutableHeaders

from .auth import verify_request
from .audio import adjust_pcm_speed, decode_upload_to_audio_data
from .concurrency import OverloadedError, Priority, parse_priority_headers
from .config import load_settings
from .plugin_loader import PluginHost
from lib.Logger import log


class SpeechRequest(BaseModel):
    model: str | None = None
    input: str = Field(min_length=1)
    voice: str | None = None
    response_format: Literal["wav", "pcm"] | None = None
    speed: float | None = Field(default=None, ge=0.25, le=4.0)


class EmbeddingsRequest(BaseModel):
    input: str | list[str]
    model: str | None = None


settings: dict[str, Any] = {}
host: PluginHost | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global settings, host
    settings = load_settings()
    app.state.settings = settings
    host = PluginHost(settings["plugins_dir"], settings).load()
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


app = FastAPI(title="COVAS Plugin Host", version="0.2.0", lifespan=lifespan)
app.add_middleware(RequestInstrumentationMiddleware)


def _next_chunk(iterator: Iterator[bytes]) -> tuple[bool, bytes]:
    try:
        return True, next(iterator)
    except StopIteration:
        return False, b""


def _finite_embedding(values: list[float]) -> list[float]:
    return [float(value) if math.isfinite(float(value)) else 0.0 for value in values]


def _acquire_inference_slot(
    current: PluginHost,
    kind: str,
    priority: Priority,
    fail_fast: bool,
) -> tuple[Any, Callable[[], None]]:
    """Acquire host-wide concurrency slot and modality model instance atomically."""
    limiter = getattr(current, "request_limiter", None)
    pools = getattr(current, "model_pools", {})
    pool = pools.get(kind) if isinstance(pools, dict) else None

    acquired_limiter = False
    model: Any = None
    try:
        if limiter is not None:
            limiter.acquire(priority=priority, fail_fast=fail_fast)
            acquired_limiter = True

        if pool is None:
            model = getattr(current, f"{kind}_model", None)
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


def _transcribe(
    audio: Any,
    language: str | None,
    prompt: str | None,
    model: Any | None = None,
) -> str:
    model = model or _host().stt_model
    if model is None:
        raise HTTPException(status_code=503, detail="STT model is not available")

    options = {
        key: value
        for key, value in {"language": language, "prompt": prompt}.items()
        if value and value.strip()
    }
    if not options:
        return model.transcribe(audio)

    parameters = inspect.signature(model.transcribe).parameters
    accepts_extra_keywords = any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())
    unsupported = [key for key in options if key not in parameters and not accepts_extra_keywords]
    if "prompt" in unsupported:
        options.pop("prompt")
        unsupported.remove("prompt")
    if unsupported:
        raise HTTPException(
            status_code=422,
            detail=f"STT model does not support: {', '.join(unsupported)}",
        )
    return model.transcribe(audio, **options)


def _start_speech_iterator(model: Any, text: str, voice: str, speed: float) -> Iterator[bytes]:
    return iter(adjust_pcm_speed(model.synthesize(text, voice), speed))


async def _stream_audio(
    request: Request,
    model: Any,
    text: str,
    voice: str,
    speed: float,
    include_wav_header: bool,
    release_slot: Callable[[], None],
) -> Any:
    iterator: Iterator[bytes] | None = None
    loop = asyncio.get_running_loop()
    # Generators may hold thread-owned locks across yields. Keep creation,
    # every next(), and close() for this response on the same worker thread.
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-stream") as executor:
            try:
                iterator = await loop.run_in_executor(executor, _start_speech_iterator, model, text, voice, speed)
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
    return {
        "status": "ok" if ready else "degraded",
        "plugins": [loaded.manifest.__dict__ for loaded in current.plugins],
        "providers": current.model_list(),
        "failed_plugins": current.failed_plugins,
        "stt_ready": current.stt_model is not None,
        "tts_ready": current.tts_model is not None,
        "embedding_ready": current.embedding_model is not None,
        "max_concurrent_requests": limiter.limit if limiter is not None else None,
        "active_requests": limiter.active if limiter is not None else 0,
        "model_concurrency": {
            kind: pool.size if pool is not None else 0
            for kind, pool in getattr(current, "model_pools", {}).items()
        },
    }


@app.get("/v1/models")
def list_models(auth: Any = Depends(verify_request)) -> dict[str, Any]:
    return {"object": "list", "data": _host().model_list()}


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
    if current.stt_model is None:
        raise HTTPException(status_code=503, detail="STT model is not available")

    requested_model = model or settings.get("stt", {}).get("provider")
    if requested_model and requested_model != settings.get("stt", {}).get("provider"):
        raise HTTPException(status_code=404, detail=f"STT model not loaded: {requested_model}")

    priority, fail_fast = parse_priority_headers(request.headers)
    data = await file.read()
    try:
        audio = decode_upload_to_audio_data(data, file.filename)
        stt_model, release_slot = await anyio.to_thread.run_sync(
            _acquire_inference_slot, current, "stt", priority, fail_fast
        )
        try:
            text = await anyio.to_thread.run_sync(_transcribe, audio, language, prompt, stt_model)
        finally:
            release_slot()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if response_format == "text":
        return PlainTextResponse(text)
    return JSONResponse({"text": text})


@app.post("/v1/audio/speech")
async def create_speech(
    request: Request,
    speech_request: SpeechRequest,
    auth: Any = Depends(verify_request),
) -> StreamingResponse:
    current = _host()
    if current.tts_model is None:
        raise HTTPException(status_code=503, detail="TTS model is not available")

    configured_tts = settings.get("tts", {})
    requested_model = speech_request.model or configured_tts.get("provider")
    if requested_model and requested_model != configured_tts.get("provider"):
        raise HTTPException(status_code=404, detail=f"TTS model not loaded: {requested_model}")

    voice = speech_request.voice or configured_tts.get("voice")
    if not voice:
        raise HTTPException(status_code=422, detail="TTS voice must be specified in the request or settings")
    response_format = speech_request.response_format or configured_tts.get("response_format", "wav")

    priority, fail_fast = parse_priority_headers(request.headers)
    tts_model, release_slot = await anyio.to_thread.run_sync(
        _acquire_inference_slot, current, "tts", priority, fail_fast
    )
    try:
        include_wav_header = response_format != "pcm"
        media_type = "audio/pcm" if response_format == "pcm" else "audio/wav"
        return StreamingResponse(
            _stream_audio(
                request,
                tts_model,
                speech_request.input,
                voice,
                speech_request.speed or 1.0,
                include_wav_header,
                release_slot,
            ),
            media_type=media_type,
        )
    except Exception as exc:
        release_slot()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/embeddings")
async def create_embeddings(
    http_request: Request,
    request: EmbeddingsRequest,
    auth: Any = Depends(verify_request),
) -> dict[str, Any]:
    current = _host()
    if current.embedding_model is None:
        raise HTTPException(status_code=503, detail="Embedding model is not available")

    configured_embedding = settings.get("embedding", {})
    requested_model = request.model or configured_embedding.get("provider")
    if requested_model and requested_model != configured_embedding.get("provider"):
        raise HTTPException(status_code=404, detail=f"Embedding model not loaded: {requested_model}")

    priority, fail_fast = parse_priority_headers(http_request.headers)
    inputs = request.input if isinstance(request.input, list) else [request.input]

    def _run_embeddings(embedding_model: Any) -> tuple[str | None, list[dict[str, Any]]]:
        items: list[dict[str, Any]] = []
        resolved_model = requested_model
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

    embedding_model, release_slot = await anyio.to_thread.run_sync(
        _acquire_inference_slot, current, "embedding", priority, fail_fast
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
