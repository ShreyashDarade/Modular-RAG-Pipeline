"""``ToolProvider`` over any number of MCP servers (streamable HTTP or stdio), using the official ``mcp`` library.

One connection per server is opened on first use and kept. It lives in a task of its own, because the
library requires a connection to be closed by the task that opened it, while requests come from many tasks.
An unreachable server does not take the system down: its tools are missing until it is back, which is logged
and visible in ``GET /api/v1/tools``.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from src.adapters.runtime.metrics import UPSTREAM_ERRORS, UPSTREAM_LATENCY
from src.core.errors import ProviderUnavailableError, ToolError
from src.core.logger import logger
from src.core.types import ToolCall, ToolSpec, ToolUse
from src.ports.tools import ToolServerStatus

if TYPE_CHECKING:
    from src.core.specs import McpServerSpec

#: After a failed connection, how long the server is left alone before the next attempt.
RETRY_SECONDS = 30.0
_NAME = re.compile(r"[^a-zA-Z0-9_-]")


def _reason(exc: BaseException) -> str:
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}"[:300]


class _Server:
    def __init__(self, name: str, spec: McpServerSpec, max_chars: int) -> None:
        self.name = name
        self.spec = spec
        self.error: str | None = None
        self.tools: dict[str, tuple[str, ToolSpec]] = {}  # offered name -> (the server's own name, spec)
        self._max_chars = max_chars
        self._client: Any = None
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._lock = asyncio.Lock()
        self._retry_at = 0.0

    @property
    def connected(self) -> bool:
        return self._client is not None

    @asynccontextmanager
    async def _open(self) -> AsyncIterator[Any]:
        from mcp import Client
        from mcp.client.stdio import StdioServerParameters

        spec = self.spec
        if spec.transport == "stdio":
            env = {k: v.get_secret_value() for k, v in spec.env.items()}
            params = StdioServerParameters(command=spec.command, args=list(spec.args), env=env)
            async with Client(params, read_timeout_seconds=spec.timeout_seconds) as client:
                yield client
            return
        import httpx2
        from mcp.client.streamable_http import streamable_http_client

        headers = {k: v.get_secret_value() for k, v in spec.headers.items()}
        if spec.token is not None:
            headers["Authorization"] = f"Bearer {spec.token.get_secret_value()}"
        password = spec.password.get_secret_value() if spec.password else ""
        auth = httpx2.BasicAuth(spec.username, password) if spec.username else None
        async with httpx2.AsyncClient(headers=headers, auth=auth, timeout=spec.timeout_seconds) as http:
            transport = streamable_http_client(spec.url, http_client=http)
            async with Client(transport, read_timeout_seconds=spec.timeout_seconds) as client:
                yield client

    async def _run(self, ready: asyncio.Future[None], stop: asyncio.Event) -> None:
        try:
            async with self._open() as client:
                self.tools = await self._list(client)
                self._client, self.error = client, None
                if not ready.done():
                    ready.set_result(None)
                await stop.wait()
        except Exception as exc:
            self.error = _reason(exc)
            if not ready.done():
                ready.set_exception(ToolError(f"MCP server '{self.name}': {self.error}"))
            else:
                logger.warning("connection to MCP server '%s' ended: %s", self.name, self.error)
        finally:
            self._client = None

    async def _list(self, client: Any) -> dict[str, tuple[str, ToolSpec]]:
        found: dict[str, tuple[str, ToolSpec]] = {}
        available: list[Any] = []
        cursor: str | None = None
        while True:
            page = await client.list_tools(cursor=cursor) if cursor else await client.list_tools()
            available += page.tools
            cursor = page.next_cursor
            if not cursor:
                break
        missing = set(self.spec.tools) - {t.name for t in available}
        if missing:
            raise ToolError(f"it has no tool named {', '.join(sorted(missing))}")
        for tool in available:
            destructive = tool.annotations is not None and tool.annotations.destructive_hint is True
            if tool.name not in self.spec.tools and (self.spec.tools or destructive):
                continue
            offered = _NAME.sub("_", f"{self.name}__{tool.name}")[:64]
            description = f"{tool.description or tool.title or tool.name} (from {self.name})"
            found[offered] = (tool.name, ToolSpec(offered, description, dict(tool.input_schema)))
        return found

    async def connect(self) -> None:
        async with self._lock:
            if self.connected:
                return
            if time.monotonic() < self._retry_at:
                raise ToolError(f"MCP server '{self.name}' is unavailable: {self.error}")
            await self._disconnect()
            ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._stop = asyncio.Event()
            self._task = asyncio.create_task(self._run(ready, self._stop))
            try:
                await asyncio.wait_for(ready, self.spec.timeout_seconds)
            except (ToolError, TimeoutError) as exc:
                self.error = self.error or f"no answer within {self.spec.timeout_seconds:g}s"
                self._retry_at = time.monotonic() + RETRY_SECONDS
                await self._disconnect()
                UPSTREAM_ERRORS.labels(f"mcp:{self.name}", "connect").inc()
                raise ToolError(f"MCP server '{self.name}' is unavailable: {self.error}") from exc
            logger.info("connected to MCP server '%s' (%d tools)", self.name, len(self.tools))

    async def _disconnect(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        self._stop.set()
        done, _ = await asyncio.wait({task}, timeout=5)
        if not done:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def call(self, call: ToolCall) -> ToolUse:
        started = time.perf_counter()
        try:
            await self.connect()
            result = await self._client.call_tool(self.tools[call.name][0], call.arguments)
        except Exception as exc:
            UPSTREAM_ERRORS.labels(f"mcp:{self.name}", "call").inc()
            logger.warning("tool %s failed: %s", call.name, _reason(exc))
            async with self._lock:  # the connection may be broken: the next call opens a new one
                await self._disconnect()
            return ToolUse(call.name, call.arguments, False, _reason(exc))
        UPSTREAM_LATENCY.labels(f"mcp:{self.name}", "call").observe(time.perf_counter() - started)
        text = "\n".join(c.text for c in result.content if getattr(c, "text", None))
        if not text and result.structured_content is not None:
            text = json.dumps(result.structured_content, ensure_ascii=False)
        if len(text) > self._max_chars:
            text = f"{text[: self._max_chars]}\n[truncated: {len(text)} characters in total]"
        return ToolUse(call.name, call.arguments, not result.is_error, text or "(no text in the result)")

    async def close(self) -> None:
        async with self._lock:
            await self._disconnect()


class McpToolProvider:
    def __init__(self, servers: Mapping[str, McpServerSpec], *, max_result_chars: int) -> None:
        try:
            import mcp  # noqa: F401
        except ImportError as exc:
            raise ProviderUnavailableError("MCP servers need: pip install 'ai-rag-info[mcp]'") from exc
        self._servers = [_Server(name, spec, max_result_chars) for name, spec in sorted(servers.items())]

    async def _connect_all(self) -> None:
        for server, outcome in zip(
            self._servers,
            await asyncio.gather(*(s.connect() for s in self._servers), return_exceptions=True),
            strict=True,
        ):
            if isinstance(outcome, ToolError):
                logger.warning("tools of '%s' are not offered: %s", server.name, outcome)
            elif isinstance(outcome, BaseException):
                raise outcome

    async def tools(self) -> Sequence[ToolSpec]:
        await self._connect_all()
        return [spec for s in self._servers if s.connected for _, spec in s.tools.values()]

    async def call(self, call: ToolCall) -> ToolUse:
        for server in self._servers:
            if call.name in server.tools:
                return await server.call(call)
        return ToolUse(call.name, call.arguments, False, f"there is no tool named '{call.name}'")

    async def status(self) -> Sequence[ToolServerStatus]:
        await self._connect_all()
        return [
            ToolServerStatus(
                s.name,
                s.spec.transport,
                s.connected,
                tuple(spec for _, spec in s.tools.values()) if s.connected else (),
                None if s.connected else s.error,
            )
            for s in self._servers
        ]

    async def close(self) -> None:
        for server in self._servers:
            await server.close()
