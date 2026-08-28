"""Real production LLM provider, backed by Google Gemini.

Mirrors the pacing/retry pattern already proven in the sibling project
(src/llm.py there): a minimum inter-call interval plus bounded retries with
backoff on retryable upstream errors (429/5xx). Only ever instantiated when
LLM_PROVIDER=gemini and GEMINI_API_KEY is set (see llm/factory.py).
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel

from safety_agent.llm.types import LLMMessage, LLMResponse, StructuredLLMResponse
from safety_agent.models.common import TokenUsage

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_CODES = {429, 500, 502, 503, 504}
_AUDIO_MIME_BY_SUFFIX = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
}


class GeminiProvider:
    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        temperature: float = 0.0,
        min_call_interval_seconds: float = 0.0,
        max_attempts: int = 4,
    ) -> None:
        self.model_name = model_name
        self._client = genai.Client(api_key=api_key)
        self._temperature = temperature
        self._min_call_interval = min_call_interval_seconds
        self._max_attempts = max_attempts
        self._last_call_ts = 0.0

    def _content_parts(self, message: LLMMessage) -> list[genai_types.Part]:
        parts: list[genai_types.Part] = [genai_types.Part.from_text(text=message.content)]
        for image_path in message.image_paths:
            data = Path(image_path).read_bytes()
            mime = "image/gif" if image_path.endswith(".gif") else "image/jpeg"
            parts.append(genai_types.Part.from_bytes(data=data, mime_type=mime))
        for audio_path in message.audio_paths:
            data = Path(audio_path).read_bytes()
            mime = _AUDIO_MIME_BY_SUFFIX.get(Path(audio_path).suffix.lower(), "audio/wav")
            parts.append(genai_types.Part.from_bytes(data=data, mime_type=mime))
        return parts

    async def _pace(self) -> None:
        if self._min_call_interval <= 0 or not self._last_call_ts:
            return
        elapsed = time.monotonic() - self._last_call_ts
        if elapsed < self._min_call_interval:
            await asyncio.sleep(self._min_call_interval - elapsed)

    async def _call(self, *, contents: list, config: genai_types.GenerateContentConfig):
        await self._pace()
        last_err: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = await self._client.aio.models.generate_content(
                    model=self.model_name, contents=contents, config=config
                )
                self._last_call_ts = time.monotonic()
                return response
            except genai_errors.ClientError as e:
                self._last_call_ts = time.monotonic()
                last_err = e
                code = getattr(e, "code", None)
                if code not in _RETRYABLE_CODES or attempt == self._max_attempts:
                    raise
                await asyncio.sleep(min(30.0, 2.0**attempt))
        assert last_err is not None  # pragma: no cover - unreachable, loop always returns/raises
        raise last_err

    @staticmethod
    def _usage(response) -> TokenUsage:
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            return TokenUsage()
        return TokenUsage(
            input_tokens=getattr(meta, "prompt_token_count", 0) or 0,
            output_tokens=getattr(meta, "candidates_token_count", 0) or 0,
        )

    async def generate(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int = 2048
    ) -> LLMResponse:
        contents = [self._content_parts(m) for m in messages]
        config = genai_types.GenerateContentConfig(
            system_instruction=system,
            temperature=self._temperature,
            max_output_tokens=max_tokens,
        )
        response = await self._call(contents=contents[-1] if contents else [], config=config)
        return LLMResponse(
            text=response.text or "", usage=self._usage(response), model=self.model_name
        )

    async def structured_output(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        schema: type[T],
        max_tokens: int = 2048,
    ) -> StructuredLLMResponse[T]:
        parts = self._content_parts(messages[-1]) if messages else []
        config = genai_types.GenerateContentConfig(
            system_instruction=system,
            temperature=self._temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
            response_schema=schema,
        )
        response = await self._call(contents=parts, config=config)
        parsed = response.parsed
        if parsed is None or not isinstance(parsed, schema):
            parsed = schema.model_validate_json(response.text)
        return StructuredLLMResponse(
            parsed=parsed,
            usage=self._usage(response),
            model=self.model_name,
            raw_text=response.text or "",
        )

    async def embed(self, text: str, *, model: str = "models/gemini-embedding-001") -> list[float]:
        response = await self._client.aio.models.embed_content(model=model, contents=text)
        assert response.embeddings, "Gemini embed_content returned no embeddings"
        values = response.embeddings[0].values
        assert values is not None
        return list(values)
