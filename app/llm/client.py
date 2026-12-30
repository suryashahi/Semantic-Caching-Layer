"""Async LLM client adapters (Mock, OpenAI, Gemini)."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Optional, Protocol

from app.config import Settings

logger = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    """Rough whitespace/char heuristic (~4 chars per token) when API omits usage."""
    return max(1, (len(text) + 3) // 4)


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    price_per_1k_input: float,
    price_per_1k_output: float,
) -> float:
    return (
        (prompt_tokens / 1000.0) * price_per_1k_input
        + (completion_tokens / 1000.0) * price_per_1k_output
    )


@dataclass(slots=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    cost_usd: float


class LLMClient(Protocol):
    provider_name: str
    model_name: str

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse: ...


class MockLLMClient:
    """Deterministic zero-key LLM client for local demos and automated tests."""

    provider_name = "mock"

    def __init__(
        self,
        model_name: str = "mock-llm-v1",
        *,
        simulated_latency_ms: float = 350.0,
        price_per_1k_input: float = 0.00015,
        price_per_1k_output: float = 0.00060,
    ) -> None:
        self.model_name = model_name
        self._simulated_latency_ms = simulated_latency_ms
        self._price_in = price_per_1k_input
        self._price_out = price_per_1k_output

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        if self._simulated_latency_ms > 0:
            await asyncio.sleep(self._simulated_latency_ms / 1000.0)

        low = prompt.lower()
        if "password" in low:
            text = (
                "Click 'Forgot Password' on the sign-in screen, enter your account email, "
                "and follow the verification link to set a new password."
            )
        elif "refund" in low:
            text = (
                "Refund requests are processed through Billing Settings > Invoices within "
                "the eligible plan window and returned to your original payment method."
            )
        elif "2fa" in low or "two-factor" in low:
            text = (
                "Open Security Settings > Two-Factor Authentication to configure or update "
                "your authenticator app and backup recovery codes."
            )
        else:
            text = (
                f"[MockLLM] Processed request ({len(prompt)} chars): "
                f"Here is a concise answer to '{prompt.strip()[:120]}'."
            )

        prompt_tokens = estimate_tokens((system_prompt or "") + prompt)
        completion_tokens = estimate_tokens(text)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            text=text,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            cost_usd=estimate_cost_usd(
                prompt_tokens, completion_tokens, self._price_in, self._price_out
            ),
        )


class OpenAILLMClient:
    """Async OpenAI chat completion client."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gpt-4o-mini",
        *,
        price_per_1k_input: float = 0.00015,
        price_per_1k_output: float = 0.00060,
    ) -> None:
        from openai import AsyncOpenAI

        self.model_name = model_name
        self._client = AsyncOpenAI(api_key=api_key)
        self._price_in = price_per_1k_input
        self._price_out = price_per_1k_output

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        t0 = time.perf_counter()
        resp = await self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        prompt_tokens = int(usage.prompt_tokens) if usage else estimate_tokens(prompt)
        completion_tokens = (
            int(usage.completion_tokens) if usage else estimate_tokens(text)
        )
        return LLMResponse(
            text=text,
            model=resp.model or self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            cost_usd=estimate_cost_usd(
                prompt_tokens, completion_tokens, self._price_in, self._price_out
            ),
        )


class GeminiLLMClient:
    """Async Google Gemini client using google-genai SDK."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
        *,
        price_per_1k_input: float = 0.00015,
        price_per_1k_output: float = 0.00060,
    ) -> None:
        from google import genai
        from google.genai import types

        self.model_name = model_name
        self._client = genai.Client(api_key=api_key)
        self._types = types
        self._price_in = price_per_1k_input
        self._price_out = price_per_1k_output

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt
        gen_config = self._types.GenerateContentConfig(**config_kwargs)

        t0 = time.perf_counter()
        resp = await asyncio.to_thread(
            self._client.models.generate_content,
            model=self.model_name,
            contents=prompt,
            config=gen_config,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = resp.text or ""
        meta = getattr(resp, "usage_metadata", None)
        prompt_tokens = (
            int(getattr(meta, "prompt_token_count", 0) or 0) or estimate_tokens(prompt)
        )
        completion_tokens = (
            int(getattr(meta, "candidates_token_count", 0) or 0) or estimate_tokens(text)
        )
        return LLMResponse(
            text=text,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            cost_usd=estimate_cost_usd(
                prompt_tokens, completion_tokens, self._price_in, self._price_out
            ),
        )


def build_llm_client(settings: Settings) -> LLMClient:
    """Build the configured LLM client, falling back to Mock if API keys are missing."""
    provider = settings.llm_provider

    if provider == "openai":
        if not settings.openai_api_key:
            logger.warning("OPENAI_API_KEY not set; falling back to MockLLMClient")
            return MockLLMClient(
                simulated_latency_ms=settings.mock_llm_latency_ms,
                price_per_1k_input=settings.price_per_1k_input_usd,
                price_per_1k_output=settings.price_per_1k_output_usd,
            )
        return OpenAILLMClient(
            api_key=settings.openai_api_key,
            model_name=settings.openai_model,
            price_per_1k_input=settings.price_per_1k_input_usd,
            price_per_1k_output=settings.price_per_1k_output_usd,
        )

    if provider == "gemini":
        if not settings.gemini_api_key:
            logger.warning("GEMINI_API_KEY not set; falling back to MockLLMClient")
            return MockLLMClient(
                simulated_latency_ms=settings.mock_llm_latency_ms,
                price_per_1k_input=settings.price_per_1k_input_usd,
                price_per_1k_output=settings.price_per_1k_output_usd,
            )
        return GeminiLLMClient(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            price_per_1k_input=settings.price_per_1k_input_usd,
            price_per_1k_output=settings.price_per_1k_output_usd,
        )

    return MockLLMClient(
        simulated_latency_ms=settings.mock_llm_latency_ms,
        price_per_1k_input=settings.price_per_1k_input_usd,
        price_per_1k_output=settings.price_per_1k_output_usd,
    )
