from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from src.core.types import ToolCall, ToolSpec, ToolUse


@dataclass(frozen=True, slots=True)
class ToolServerStatus:
    name: str
    transport: str
    connected: bool
    tools: tuple[ToolSpec, ...]
    error: str | None = None


class ToolProvider(Protocol):
    """Tools a chat model may call."""

    async def tools(self) -> Sequence[ToolSpec]: ...

    async def call(self, call: ToolCall) -> ToolUse:
        """Run one call. A failing tool is a ``ToolUse`` with ``ok=False``: the model sees the error and can
        react to it."""

    async def status(self) -> Sequence[ToolServerStatus]: ...

    async def close(self) -> None: ...
