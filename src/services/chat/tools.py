from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

from src.adapters.runtime.concurrency import run_all
from src.core.errors import ModelError
from src.core.types import ChatMessage, ToolSpec, ToolUse
from src.ports.models import ChatModel
from src.ports.tools import ToolProvider


async def answer_with_tools(
    chat: ChatModel,
    messages: Sequence[ChatMessage],
    provider: ToolProvider,
    tools: Sequence[ToolSpec],
    max_steps: int,
) -> AsyncIterator[ToolUse | str]:
    """Let the model call tools until it answers: yields every ``ToolUse``, then the answer text.

    Calls of one step run concurrently. After ``max_steps`` steps the model is told to answer with what it has.
    """
    conversation = list(messages)
    for step in range(max_steps + 1):
        if step == max_steps:
            conversation.append(ChatMessage("user", "Answer now with what you have, without calling a tool."))
        turn = await chat.respond(conversation, tools)
        if not turn.tool_calls or step == max_steps:
            if not turn.text.strip():
                raise ModelError(f"{chat.model_id}: no answer after {step} tool step(s)")
            yield turn.text
            return
        conversation.append(ChatMessage("assistant", turn.text, tool_calls=turn.tool_calls))
        uses = await run_all(provider.call(call) for call in turn.tool_calls)
        for call, use in zip(turn.tool_calls, uses, strict=True):
            content = use.result if use.ok else f"The tool failed: {use.result}"
            conversation.append(ChatMessage("tool", content, tool_call_id=call.id))
            yield use
