from __future__ import annotations

import inspect
from typing import Any, Callable, Literal

import numpy as np
import speech_recognition as sr
from fastapi import HTTPException

from lib.Models import STTAudioStream, StreamingSTTModel


STT_STREAM_SAMPLE_RATE = 16_000
STT_STREAM_CHANNELS = 1
STT_STREAM_SAMPLE_WIDTH = 2
STT_STREAM_BYTES_PER_SEC = STT_STREAM_SAMPLE_RATE * STT_STREAM_CHANNELS * STT_STREAM_SAMPLE_WIDTH
_DEFAULT_TRANSCRIBE_CHUNK_BYTES = 16_000  # 0.5 s at 16 kHz mono PCM16

StreamingMode = Literal["native", "buffered"]


def is_streaming_stt_model(model: Any) -> bool:
    """Return True if the model implements the streaming STT interface."""
    if model is None:
        return False
    if isinstance(model, StreamingSTTModel):
        return True
    return callable(getattr(model, "create_stream", None))


def validate_stt_options(
    target_callable: Callable[..., Any],
    *,
    language: str | None = None,
    prompt: str | None = None,
    extra_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and filter STT keyword options against a plugin callable's signature."""
    options: dict[str, Any] = {}
    if extra_options:
        for key, value in extra_options.items():
            if value is not None and (not isinstance(value, str) or value.strip()):
                options[key] = value
    for key, value in {"language": language, "prompt": prompt}.items():
        if value and value.strip():
            options[key] = value

    if not options:
        return {}

    parameters = inspect.signature(target_callable).parameters
    accepts_extra_keywords = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    unsupported = [key for key in options if key not in parameters and not accepts_extra_keywords]
    if "prompt" in unsupported and not (extra_options and "prompt" in extra_options):
        options.pop("prompt")
        unsupported.remove("prompt")
    if unsupported:
        raise HTTPException(
            status_code=422,
            detail=f"STT model does not support: {', '.join(unsupported)}",
        )
    return options


def close_stt_stream(stream: Any) -> None:
    """Best-effort cleanup for abandoned or finished STTAudioStream instances."""
    if stream is None:
        return
    for method_name in ("close", "cancel"):
        fn = getattr(stream, method_name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
            return


class BufferedSTTAudioStream(STTAudioStream):
    """Compatibility adapter exposing any non-streaming STTModel as an STTAudioStream."""

    def __init__(
        self,
        model: Any,
        *,
        options: dict[str, Any] | None = None,
        sample_rate: int = STT_STREAM_SAMPLE_RATE,
        sample_width: int = STT_STREAM_SAMPLE_WIDTH,
    ) -> None:
        self._model = model
        self._options = dict(options or {})
        self._sample_rate = sample_rate
        self._sample_width = sample_width
        self._buffer = bytearray()
        self._closed = False
        self._finished = False

    def accept_audio(self, pcm: bytes) -> None:
        if self._finished or self._closed or not pcm:
            return
        self._buffer.extend(pcm)

    def finish(self) -> str:
        if self._finished or self._closed:
            return ""
        self._finished = True
        usable = len(self._buffer) - (len(self._buffer) % self._sample_width)
        raw = bytes(self._buffer[:usable])
        self._buffer.clear()
        if not raw:
            return ""
        audio = sr.AudioData(raw, sample_rate=self._sample_rate, sample_width=self._sample_width)
        if self._options:
            text = self._model.transcribe(audio, **self._options)
        else:
            text = self._model.transcribe(audio)
        return str(text) if text is not None else ""

    def close(self) -> None:
        self._closed = True
        self._buffer.clear()


def open_stt_stream(
    model: Any,
    *,
    language: str | None = None,
    prompt: str | None = None,
    extra_options: dict[str, Any] | None = None,
) -> tuple[STTAudioStream, StreamingMode]:
    """Open an STTAudioStream for either a native streaming model or a buffered non-streaming model."""
    if model is None:
        raise HTTPException(status_code=503, detail="STT model is not available")

    if is_streaming_stt_model(model):
        options = validate_stt_options(
            model.create_stream,
            language=language,
            prompt=prompt,
            extra_options=extra_options,
        )
        stream = model.create_stream(**options) if options else model.create_stream()
        return stream, "native"

    options = validate_stt_options(
        model.transcribe,
        language=language,
        prompt=prompt,
        extra_options=extra_options,
    )
    return BufferedSTTAudioStream(model, options=options), "buffered"


def transcribe_via_stream(
    model: Any,
    audio: Any,
    *,
    options: dict[str, Any] | None = None,
    chunk_bytes: int = _DEFAULT_TRANSCRIBE_CHUNK_BYTES,
) -> str:
    """Compatibility helper that drives a StreamingSTTModel from a buffered AudioData upload."""
    if hasattr(audio, "get_raw_data"):
        pcm = audio.get_raw_data(
            convert_rate=STT_STREAM_SAMPLE_RATE,
            convert_width=STT_STREAM_SAMPLE_WIDTH,
        )
    else:
        pcm = getattr(audio, "frame_data", b"") or b""

    usable = len(pcm) - (len(pcm) % STT_STREAM_SAMPLE_WIDTH)
    if usable <= 0:
        return ""
    pcm = pcm[:usable]

    stream = model.create_stream(**options) if options else model.create_stream()
    try:
        step = max(STT_STREAM_SAMPLE_WIDTH, chunk_bytes - (chunk_bytes % STT_STREAM_SAMPLE_WIDTH))
        for offset in range(0, len(pcm), step):
            stream.accept_audio(pcm[offset : offset + step])
        text = stream.finish()
        return str(text) if text is not None else ""
    finally:
        close_stt_stream(stream)


def transcribe_audio(
    model: Any,
    audio: Any,
    *,
    language: str | None = None,
    prompt: str | None = None,
    extra_options: dict[str, Any] | None = None,
) -> str:
    """Transcribe a buffered AudioData using either a non-streaming or streaming STT model."""
    if model is None:
        raise HTTPException(status_code=503, detail="STT model is not available")

    has_transcribe = callable(getattr(model, "transcribe", None))
    uses_base_streaming_transcribe = (
        is_streaming_stt_model(model)
        and (not has_transcribe or type(model).transcribe is StreamingSTTModel.transcribe)
    )

    if uses_base_streaming_transcribe:
        options = validate_stt_options(
            model.create_stream,
            language=language,
            prompt=prompt,
            extra_options=extra_options,
        )
        return transcribe_via_stream(model, audio, options=options)

    options = validate_stt_options(
        model.transcribe,
        language=language,
        prompt=prompt,
        extra_options=extra_options,
    )
    if not options:
        text = model.transcribe(audio)
    else:
        text = model.transcribe(audio, **options)
    return str(text) if text is not None else ""


class PCMStreamNormalizer:
    """Frame-aligns incoming PCM chunks and normalizes to 16 kHz mono signed 16-bit LE PCM."""

    def __init__(
        self,
        *,
        sample_rate: int = STT_STREAM_SAMPLE_RATE,
        channels: int = STT_STREAM_CHANNELS,
        sample_width: int = STT_STREAM_SAMPLE_WIDTH,
    ) -> None:
        if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or not 8000 <= sample_rate <= 96000:
            raise HTTPException(
                status_code=422,
                detail=f"sample_rate must be an integer between 8000 and 96000 (got {sample_rate!r})",
            )
        if channels not in (1, 2):
            raise HTTPException(
                status_code=422,
                detail=f"channels must be 1 or 2 (got {channels!r})",
            )
        if sample_width != 2:
            raise HTTPException(
                status_code=422,
                detail=f"Only 16-bit signed LE PCM (sample_width=2) is supported (got {sample_width!r})",
            )

        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_width = sample_width
        self.frame_bytes = channels * sample_width
        self.input_bytes_per_sec = sample_rate * self.frame_bytes
        self.total_input_bytes = 0
        self._pending = bytearray()

    @property
    def duration_sec(self) -> float:
        return round(self.total_input_bytes / float(self.input_bytes_per_sec), 3)

    def push(self, chunk: bytes) -> bytes:
        if not chunk:
            return b""
        self.total_input_bytes += len(chunk)
        self._pending.extend(chunk)
        usable = len(self._pending) - (len(self._pending) % self.frame_bytes)
        if usable <= 0:
            return b""
        raw = bytes(self._pending[:usable])
        del self._pending[:usable]

        if self.sample_rate == STT_STREAM_SAMPLE_RATE and self.channels == 1:
            return raw

        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        if self.channels == 2:
            samples = samples.reshape(-1, 2).mean(axis=1)
        if self.sample_rate != STT_STREAM_SAMPLE_RATE and samples.size > 0:
            out_len = max(1, int(round(samples.size * STT_STREAM_SAMPLE_RATE / float(self.sample_rate))))
            if samples.size == 1:
                samples = np.repeat(samples, out_len)
            else:
                x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
                x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
                samples = np.interp(x_new, x_old, samples).astype(np.float32)
        return np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()
