from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.adapters.models.registry import ModelRegistry
from src.core.errors import InvalidRequestError
from src.core.types import (
    AnswerOptions,
    AnswerResult,
    ChatMessage,
    RetrievalResult,
    RetrievalScope,
    RetrievedDocument,
    ToolSpec,
    ToolUse,
)
from src.ports.models import ChatModel
from src.ports.tools import ToolProvider
from src.services.chat.tools import answer_with_tools
from src.services.prompts.answer import PromptStyles, answer_messages
from src.services.retrieval.pipeline import RetrievalPipeline

if TYPE_CHECKING:
    from src.core.config import Settings


@dataclass(slots=True)
class PreparedAnswer:
    """Everything needed to generate: what was retrieved, the prompt, the model and the tools on offer."""

    retrieval: RetrievalResult
    documents: list[RetrievedDocument]
    messages: list[ChatMessage]
    chat: ChatModel
    tools: Sequence[ToolSpec]


class AnswerService:
    """Retrieve, then generate with the chosen model, style and tools. Retrieval and model failures
    propagate as typed errors - there is no canned "sorry, something went wrong" answer."""

    def __init__(
        self,
        *,
        retrieval: RetrievalPipeline,
        models: ModelRegistry,
        styles: PromptStyles,
        tools: ToolProvider | None,
        settings: Settings,
    ) -> None:
        self._retrieval = retrieval
        self._models = models
        self._styles = styles
        self._tools = tools
        self._tools_by_default = settings.tools_enabled
        self._max_steps = settings.tool_max_steps
        self._top_k = settings.rerank_top_k

    async def _offered_tools(self, requested: bool | None) -> Sequence[ToolSpec]:
        if requested and self._tools is None:
            raise InvalidRequestError("no MCP server is configured, so there are no tools to use")
        wanted = self._tools_by_default if requested is None else requested
        return await self._tools.tools() if self._tools is not None and wanted else ()

    async def prepare(
        self,
        query: str,
        scope: RetrievalScope,
        options: AnswerOptions,
        history: Sequence[ChatMessage] = (),
    ) -> PreparedAnswer:
        # resolved first: a wrong model or style must not cost a retrieval
        chat = self._models.chat(options.model, options.api_key)
        style = self._styles.resolve(options.style)
        tools = await self._offered_tools(options.use_tools)
        retrieval = await self._retrieval.retrieve(query, scope)
        documents = retrieval.documents[: scope.top_k or self._top_k]
        messages = answer_messages(query, documents, style, history=history, with_tools=bool(tools))
        return PreparedAnswer(retrieval, documents, messages, chat, tools)

    async def generate(self, prepared: PreparedAnswer) -> tuple[str, list[ToolUse]]:
        if not prepared.tools:
            return await prepared.chat.complete(prepared.messages), []
        uses: list[ToolUse] = []
        answer = ""
        async for item in self.stream(prepared):
            if isinstance(item, ToolUse):
                uses.append(item)
            else:
                answer += item
        return answer, uses

    def stream(self, prepared: PreparedAnswer) -> AsyncIterator[ToolUse | str]:
        """Text as it is written. With tools on offer: each tool use as it happens, then the whole answer."""
        if prepared.tools and self._tools is not None:
            return answer_with_tools(
                prepared.chat, prepared.messages, self._tools, prepared.tools, self._max_steps
            )
        return prepared.chat.stream(prepared.messages)

    async def ask(
        self, query: str, scope: RetrievalScope, options: AnswerOptions | None = None
    ) -> AnswerResult:
        prepared = await self.prepare(query, scope, options or AnswerOptions())
        answer, uses = await self.generate(prepared)
        return AnswerResult(
            query=prepared.retrieval.query,
            expanded_queries=prepared.retrieval.expanded_queries,
            answer=answer,
            model=prepared.chat.model_id,
            documents=prepared.documents,
            tool_uses=uses,
        )
