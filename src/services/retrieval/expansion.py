from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from typing import TYPE_CHECKING

from src.core.errors import RequestTimeoutError
from src.ports.models import ChatModel
from src.ports.registry import Registries
from src.ports.runtime import Cache
from src.services.prompts.retrieval import (
    ALTERNATIVES,
    BROADER_QUESTION,
    HYPOTHETICAL_ANSWER,
    rewrite_messages,
)

if TYPE_CHECKING:
    from src.core.config import Settings


class IdentityQueryExpander:
    """Selected explicitly (``query_expander = "identity"``) when expansion is not wanted."""

    async def expand(self, query: str) -> list[str]:
        return [query]


class LlmQueryExpander:
    """Asks a chat model for further things to search for next to the query itself: alternative phrasings
    (``llm``), a hypothetical answer (``hyde``) or a broader question (``step_back``). Results are cached (the same question is
    asked often, and the model is the slowest step of retrieval). A model failure or timeout is
    an error: callers that do not want an LLM in the retrieval path configure ``identity``."""

    def __init__(
        self, chat: ChatModel, cache: Cache, instructions: str, limit: int, *, timeout: float, ttl: int
    ) -> None:
        self._instructions = instructions
        self._limit = limit
        self._chat = chat
        self._cache = cache
        self._timeout = timeout
        self._ttl = ttl

    async def expand(self, query: str) -> list[str]:
        digest = hashlib.sha256(f"{self._instructions}\x1f{query}".encode()).hexdigest()
        key = f"qe:{self._chat.model_id}:{digest}"
        cached = await self._cache.get(key)
        if cached is not None:
            return json.loads(cached)
        try:
            async with asyncio.timeout(self._timeout):
                text = await self._chat.complete(rewrite_messages(self._instructions, query))
        except TimeoutError as exc:
            raise RequestTimeoutError(f"query expansion did not finish within {self._timeout}s") from exc
        variants = [query, *self._parse(text, query)[: self._limit]]
        await self._cache.set(key, json.dumps(variants).encode(), self._ttl)
        return variants

    @staticmethod
    def _parse(text: str, query: str) -> list[str]:
        seen = {query.lower().strip()}
        variants: list[str] = []
        for line in text.splitlines():
            cleaned = line.strip(" -•*")
            normalized = cleaned.lower().strip()
            if len(cleaned) >= 3 and normalized not in seen:
                variants.append(cleaned)
                seen.add(normalized)
        return variants


def _llm(instructions: str, limit: int) -> Callable[[Settings, ChatModel, Cache], LlmQueryExpander]:
    def build(settings: Settings, chat: ChatModel, cache: Cache) -> LlmQueryExpander:
        return LlmQueryExpander(
            chat,
            cache,
            instructions,
            limit,
            timeout=settings.query_expansion_timeout_seconds,
            ttl=settings.query_expansion_cache_ttl_seconds,
        )

    return build


def _identity(settings: Settings, chat: ChatModel, cache: Cache) -> IdentityQueryExpander:
    return IdentityQueryExpander()


def register_builtin_expanders(registries: Registries) -> None:
    registries.query_expanders.register("identity", _identity)
    registries.query_expanders.register("llm", _llm(ALTERNATIVES, 3))
    registries.query_expanders.register("hyde", _llm(HYPOTHETICAL_ANSWER, 1))
    registries.query_expanders.register("step_back", _llm(BROADER_QUESTION, 1))
