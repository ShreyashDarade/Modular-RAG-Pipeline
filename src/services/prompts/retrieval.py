from __future__ import annotations

from collections.abc import Sequence

from src.core.types import ChatMessage

ALTERNATIVES = (
    "You are a search query rewriter. Write 3 alternative phrasings of the user's query that would match "
    "documents the original misses: use synonyms, the full form of abbreviations, and the wording a document "
    "would use. Keep the language and every name, number and date. "
    "Return only the 3 queries as a bullet list, one per line."
)
HYPOTHETICAL_ANSWER = (
    "Write the passage of an internal document that would answer the user's question: 2 or 3 factual sentences in "
    "the style of such a document, in the language of the question. The passage is used only to search, so "
    "plausible content is fine. Return only the passage, on one line."
)
BROADER_QUESTION = (
    "Write one broader question whose answer gives the background needed for the user's question (the general "
    "policy, process or concept behind the specific case). Keep the language. Return only that question."
)
STANDALONE_QUESTION = (
    "Rewrite the user's latest message as a single standalone search query, using the conversation "
    "for any missing context (pronouns, 'it', 'that one', ...). Keep the language of the message. "
    "Return only the query, nothing else."
)


def rewrite_messages(instructions: str, query: str) -> list[ChatMessage]:
    return [ChatMessage("system", instructions), ChatMessage("user", f"Query: {query}")]


def standalone_messages(history: Sequence[ChatMessage], message: str, turns: int = 6) -> list[ChatMessage]:
    transcript = "\n".join(f"{m.role}: {m.content[:600]}" for m in history[-turns:])
    return [
        ChatMessage("system", STANDALONE_QUESTION),
        ChatMessage("user", f"Conversation:\n{transcript}\n\nLatest message: {message}"),
    ]
