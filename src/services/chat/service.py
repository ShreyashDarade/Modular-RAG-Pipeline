from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.adapters.models.registry import ModelRegistry
from src.core.errors import InvalidRequestError, NotFoundError
from src.core.types import (
    AnswerOptions,
    ChatMessage,
    ChatResult,
    RetrievalScope,
    RetrievedDocument,
    ToolUse,
)
from src.ports.runtime import ConversationStore
from src.services.chat.answer import AnswerService
from src.services.prompts.retrieval import standalone_messages

if TYPE_CHECKING:
    from src.core.config import Settings


@dataclass(slots=True)
class ChatStarted:
    conversation_id: str
    standalone_query: str
    expanded_queries: list[str]
    documents: list[RetrievedDocument]
    model: str


@dataclass(slots=True)
class ChatDelta:
    text: str


@dataclass(slots=True)
class ChatFinished:
    answer: str


ChatEvent = ChatStarted | ToolUse | ChatDelta | ChatFinished


class ChatService:
    """Multi-turn chat over retrieval.

    Each turn: load the conversation, rewrite a follow-up into a standalone query (so retrieval
    does not need the history), retrieve from the selected scope, answer with the history in
    the prompt using the chosen model, and record the turn. A conversation id is issued by the
    server on the first turn; presenting an unknown or expired id is an error, not a new chat.
    """

    def __init__(
        self,
        *,
        answers: AnswerService,
        models: ModelRegistry,
        store: ConversationStore,
        utility_model: str,
        settings: Settings,
    ) -> None:
        self._answers = answers
        self._models = models
        self._store = store
        self._utility_model = utility_model
        self._history_limit = settings.chat_history_messages
        self._history_max_chars = settings.chat_history_max_chars
        self._condense = settings.chat_condense_questions
        self._max_chars = settings.max_query_chars

    def _fit(self, history: list[ChatMessage]) -> list[ChatMessage]:
        """Drop the oldest turns until the history fits the character budget, so a long conversation
        (or a few very long messages) cannot overflow the model's context window. The most recent
        turn is always kept."""
        start = 0
        total = sum(len(m.content) for m in history)
        while total > self._history_max_chars and len(history) - start > 2:
            total -= len(history[start].content) + len(history[start + 1].content)
            start += 2
        return history[start:]

    async def _begin(self, conversation_id: str | None, message: str) -> tuple[str, list[ChatMessage], str]:
        message = message.strip()
        if not message:
            raise InvalidRequestError("message must not be empty")
        if len(message) > self._max_chars:
            raise InvalidRequestError(f"message is longer than {self._max_chars} characters")
        if conversation_id is None:
            return uuid.uuid4().hex, [], message
        history = await self._store.load(conversation_id, self._history_limit)
        if not history:
            raise NotFoundError(f"conversation '{conversation_id}' not found (unknown or expired)")
        history = self._fit(history)
        standalone = message
        if self._condense:
            standalone = (
                await self._models.chat(self._utility_model).complete(standalone_messages(history, message))
            ).strip() or message
        return conversation_id, history, standalone

    async def chat(
        self,
        message: str,
        scope: RetrievalScope,
        *,
        conversation_id: str | None = None,
        options: AnswerOptions | None = None,
    ) -> ChatResult:
        conversation_id, history, standalone = await self._begin(conversation_id, message)
        prepared = await self._answers.prepare(standalone, scope, options or AnswerOptions(), history)
        answer, uses = await self._answers.generate(prepared)
        await self._store.append(
            conversation_id, [ChatMessage("user", message.strip()), ChatMessage("assistant", answer)]
        )
        return ChatResult(
            conversation_id=conversation_id,
            answer=answer,
            standalone_query=prepared.retrieval.query,
            model=prepared.chat.model_id,
            documents=prepared.documents,
            tool_uses=uses,
        )

    async def stream(
        self,
        message: str,
        scope: RetrievalScope,
        *,
        conversation_id: str | None = None,
        options: AnswerOptions | None = None,
    ) -> AsyncIterator[ChatEvent]:
        conversation_id, history, standalone = await self._begin(conversation_id, message)
        prepared = await self._answers.prepare(standalone, scope, options or AnswerOptions(), history)
        yield ChatStarted(
            conversation_id,
            prepared.retrieval.query,
            prepared.retrieval.expanded_queries,
            prepared.documents,
            prepared.chat.model_id,
        )
        parts: list[str] = []
        async for item in self._answers.stream(prepared):
            if isinstance(item, ToolUse):
                yield item
                continue
            parts.append(item)
            yield ChatDelta(item)
        answer = "".join(parts)
        await self._store.append(
            conversation_id, [ChatMessage("user", message.strip()), ChatMessage("assistant", answer)]
        )
        yield ChatFinished(answer)

    async def history(self, conversation_id: str) -> list[ChatMessage]:
        messages = await self._store.load(conversation_id, 200)
        if not messages:
            raise NotFoundError(f"conversation '{conversation_id}' not found (unknown or expired)")
        return messages

    async def delete(self, conversation_id: str) -> None:
        if not await self._store.delete(conversation_id):
            raise NotFoundError(f"conversation '{conversation_id}' not found (unknown or expired)")
