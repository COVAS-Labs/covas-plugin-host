from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable

import speech_recognition as sr


class LLMError(Exception):
    def __init__(self, message: str, original_error: Exception | None = None):
        super().__init__(message)
        self.original_error = original_error


class LLMModel(ABC):
    model_name: str
    provider_name: str | None
    plugin_name: str | None = None

    def __init__(self, model_name: str, provider_name: str | None = None):
        self.model_name = model_name
        self.provider_name = provider_name


class EmbeddingModel(ABC):
    model_name: str
    provider_name: str | None
    plugin_name: str | None = None

    def __init__(self, model_name: str, provider_name: str | None = None):
        self.model_name = model_name
        self.provider_name = provider_name

    @abstractmethod
    def create_embedding(self, input_text: str) -> tuple[str, list[float]]:
        pass


class STTModel(ABC):
    model_name: str
    provider_name: str | None
    plugin_name: str | None = None

    def __init__(self, model_name: str, provider_name: str | None = None):
        self.model_name = model_name
        self.provider_name = provider_name

    @abstractmethod
    def transcribe(
        self,
        audio: sr.AudioData,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> str:
        pass


class STTAudioStream(ABC):
    """One utterance of 16 kHz mono PCM16 audio."""

    @abstractmethod
    def accept_audio(self, pcm: bytes) -> None:
        pass

    @abstractmethod
    def finish(self) -> str:
        pass


class StreamingSTTModel(STTModel):
    @abstractmethod
    def create_stream(self) -> STTAudioStream:
        pass

    def transcribe(self, audio: sr.AudioData) -> str:
        pcm = audio.get_raw_data(convert_rate=16_000, convert_width=2)
        if not pcm:
            return ""
        stream = self.create_stream()
        stream.accept_audio(pcm)
        return stream.finish()


class TTSModel(ABC):
    model_name: str
    provider_name: str | None
    plugin_name: str | None = None

    def __init__(self, model_name: str, provider_name: str | None = None):
        self.model_name = model_name
        self.provider_name = provider_name

    @abstractmethod
    def synthesize(self, text: str, voice: str) -> Iterable[bytes]:
        pass

    def synthesize_with_settings(self, text: str, settings: dict[str, Any]) -> Iterable[bytes]:
        """Synthesize with character-scoped provider settings while preserving legacy models."""
        return self.synthesize(text, str(settings.get("voice") or ""))
