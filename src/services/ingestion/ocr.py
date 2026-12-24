from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable

from src.ports.parsing import OcrEngine, OcrResult


class OcrEngines:
    """The OCR engines by name. Each is built on first use (loading a model is expensive, and an API replica
    that never ingests never pays for it); ``concurrency`` bounds how many images are read at once."""

    def __init__(self, factory: Callable[[str], OcrEngine], default: str, concurrency: int) -> None:
        self._factory = factory
        self._default = default
        self._engines: dict[str, OcrEngine] = {}
        self._build_lock = threading.Lock()
        self._slots = asyncio.Semaphore(concurrency)

    def _get(self, name: str) -> OcrEngine:
        with self._build_lock:
            if name not in self._engines:
                self._engines[name] = self._factory(name)
            return self._engines[name]

    async def read(self, image: bytes, language_hint: str | None, engine: str | None = None) -> OcrResult:
        async with self._slots:
            return await asyncio.to_thread(
                lambda: self._get(engine or self._default).read(image, language_hint)
            )

    async def close(self) -> None:
        for engine in self._engines.values():
            await asyncio.to_thread(engine.close)
