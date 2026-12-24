"""What the stores without a full-text engine of Elasticsearch's kind share: call instrumentation and the
tokens their lexical search is built on."""

from __future__ import annotations

import re
import time
import zlib
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from src.adapters.runtime.concurrency import Bulkhead
from src.adapters.runtime.metrics import UPSTREAM_ERRORS, UPSTREAM_LATENCY
from src.core.errors import RagError, UpstreamError

#: Python's \w misses Devanagari vowel signs, which would cut Hindi and Marathi words into pieces.
_TOKEN = re.compile(r"[\wऀ-ॿ]+", re.UNICODE)
_STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)
_K1, _B, _AVERAGE_LENGTH = 1.2, 0.75, 128


def tokens(text: str) -> list[str]:
    found = [t for t in _TOKEN.findall(text.lower()) if t not in _STOP_WORDS]
    return found or _TOKEN.findall(text.lower())  # "to be or not to be" is still a query


def searchable_text(source: dict[str, Any]) -> str:
    metadata = source.get("metadata") or {}
    name = re.split(r"[\\/]", source.get("source") or "")[-1]
    return " ".join([source.get("content", ""), str(metadata.get("table_summary") or ""), name])


def document_weights(text: str) -> dict[int, float]:
    """BM25 term weights by token hash; the store multiplies in the IDF at query time."""
    counts = Counter(tokens(text))
    norm = _K1 * (1 - _B + _B * sum(counts.values()) / _AVERAGE_LENGTH)
    weights: dict[int, float] = {}
    for token, count in counts.items():
        key = zlib.crc32(token.encode())
        weights[key] = weights.get(key, 0.0) + count * (_K1 + 1) / (count + norm)
    return weights


def query_weights(text: str) -> dict[int, float]:
    return dict.fromkeys((zlib.crc32(t.encode()) for t in tokens(text)), 1.0)


class Calls:
    """Bounds concurrency, records latency and translates the client's exceptions for one database."""

    def __init__(self, service: str, limit: int, failures: tuple[type[Exception], ...]) -> None:
        self._service = service
        self._bulkhead = Bulkhead(limit, name=service)
        self._failures = failures

    @asynccontextmanager
    async def request(
        self, operation: str, error: type[UpstreamError] = UpstreamError
    ) -> AsyncIterator[None]:
        started = time.perf_counter()
        try:
            async with self._bulkhead:
                yield
        except RagError:
            raise
        except self._failures as exc:
            UPSTREAM_ERRORS.labels(self._service, operation).inc()
            raise error(f"{self._service} {operation} failed: {type(exc).__name__}: {exc}") from exc
        finally:
            UPSTREAM_LATENCY.labels(self._service, operation).observe(time.perf_counter() - started)
