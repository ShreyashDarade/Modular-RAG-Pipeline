"""Domain value objects shared by every layer. No I/O, no third-party imports."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Literal

ContentKind = Literal["text", "table", "image"]
CONTENT_KINDS: tuple[ContentKind, ...] = ("text", "table", "image")

Role = Literal["system", "user", "assistant", "tool"]

SearchMode = Literal["hybrid", "vector", "keyword"]
SEARCH_MODES: tuple[SearchMode, ...] = ("hybrid", "vector", "keyword")

ParsingStrategy = Literal["fast", "auto", "layout", "ocr"]
PARSING_STRATEGIES: tuple[ParsingStrategy, ...] = ("fast", "auto", "layout", "ocr")


def known_fields[T](cls: type[T], stored: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a stored record this version knows. During a rolling update, or after a rollback, records
    written by a newer version carry fields that this one has never heard of."""
    names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    return {k: v for k, v in stored.items() if k in names}


def content_type_label(parser: str, kind: ContentKind) -> str:
    """Stable ``type`` label stored with each chunk (``pdf_text``, ``pdf_table``, ``image``, ...)."""
    return kind if parser == kind else f"{parser}_{kind}"


# --- chat ----------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool offered to a chat model. The model decides from ``description`` when to call it."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolUse:
    """What a tool call did, reported to the caller next to the answer."""

    name: str
    arguments: dict[str, Any]
    ok: bool
    result: str


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str
    #: Calls requested by an ``assistant`` message.
    tool_calls: tuple[ToolCall, ...] = ()
    #: The call a ``tool`` message answers.
    tool_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class ModelTurn:
    """One reply of a chat model that was offered tools: text, tool calls, or both."""

    text: str
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True, slots=True)
class AnswerOptions:
    """How to generate an answer. ``None`` always means "the configured default"."""

    #: A configured profile name, or ``provider/model`` for any model the provider offers.
    model: str | None = None
    #: The caller's own key for ``provider/model``. Used for this request only, never stored.
    api_key: str | None = field(default=None, repr=False)
    style: str | None = None
    use_tools: bool | None = None


# --- indexing ------------------------------------------------------------------------------
@dataclass(slots=True)
class ChunkRecord:
    """One searchable chunk exactly as stored in an index."""

    chunk_id: str
    content: str
    kind: ContentKind
    content_type: str
    vector: list[float]
    keywords: list[str]
    language: str
    source: str
    page: int | None
    document_id: str
    file_checksum: str
    metadata: dict[str, Any]
    sibling_chunk_ids: list[str] = field(default_factory=list)
    adjacent_chunk_ids: list[str] = field(default_factory=list)
    has_table_on_page: bool = False
    has_image_on_page: bool = False
    created_at: int = field(default_factory=lambda: int(time.time() * 1000))

    def to_source(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "content_vector": self.vector,
            "keywords": self.keywords,
            "metadata": self.metadata,
            "language": self.language,
            "source": self.source,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "file_checksum": self.file_checksum,
            "sibling_chunk_ids": self.sibling_chunk_ids,
            "adjacent_chunk_ids": self.adjacent_chunk_ids,
            "content_type": self.content_type,
            "kind": self.kind,
            "has_table_on_page": self.has_table_on_page,
            "has_image_on_page": self.has_image_on_page,
            "created_at": self.created_at,
        }


@dataclass(slots=True)
class DocumentRecord:
    """Ingestion ledger entry: one per (collection, source). Written last, so its presence with
    ``status == "complete"`` and a matching checksum proves the document is fully indexed."""

    collection: str
    source: str
    file_checksum: str
    document_id: str
    status: Literal["complete"] = "complete"
    text_chunks: int = 0
    table_chunks: int = 0
    image_chunks: int = 0
    total_pages: int = 0
    parser: str = ""
    chunker: str = ""
    parsing: str = ""
    kinds: list[str] = field(default_factory=list)
    completed_at: int = field(default_factory=lambda: int(time.time() * 1000))


# --- searching -----------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SearchRequest:
    """Backend-neutral request: rank ``index`` by lexical match to ``text`` and by similarity to
    ``vector``. Either may be omitted. ``sources`` restricts the search to those documents."""

    index: str
    text: str | None
    vector: tuple[float, ...] | None
    size: int
    sources: tuple[str, ...] = ()


@dataclass(slots=True)
class RawHit:
    id: str
    index: str
    score: float
    source: dict[str, Any]


@dataclass(slots=True)
class SearchResult:
    lexical: list[RawHit] = field(default_factory=list)
    vector: list[RawHit] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class RetrievalScope:
    """What a query is allowed to see. Empty ``sources`` means every document."""

    collections: tuple[str, ...]
    kinds: tuple[ContentKind, ...] = CONTENT_KINDS
    sources: tuple[str, ...] = ()
    mode: SearchMode | None = None
    top_k: int | None = None


@dataclass(slots=True)
class RetrievedDocument:
    content: str
    metadata: dict[str, Any]
    score: float
    collection: str
    kind: ContentKind
    index: str
    #: Set by the reranker; ``None`` until then (a legitimate score may be 0.0 or negative).
    rerank_score: float | None = None

    @property
    def final_score(self) -> float:
        return self.score if self.rerank_score is None else self.rerank_score


@dataclass(slots=True)
class RetrievalResult:
    query: str
    expanded_queries: list[str]
    documents: list[RetrievedDocument]


@dataclass(slots=True)
class AnswerResult:
    query: str
    expanded_queries: list[str]
    answer: str
    model: str
    documents: list[RetrievedDocument]
    tool_uses: list[ToolUse] = field(default_factory=list)


@dataclass(slots=True)
class ChatResult:
    conversation_id: str
    answer: str
    standalone_query: str
    model: str
    documents: list[RetrievedDocument]
    tool_uses: list[ToolUse] = field(default_factory=list)


# --- jobs ----------------------------------------------------------------------------------
@dataclass(slots=True)
class JobSpec:
    collection: str
    path: str
    force: bool = False
    image_language: str | None = None
    kinds: tuple[ContentKind, ...] | None = None
    #: Per-document overrides of the collection's chunking and parsing strategy.
    chunker: str | None = None
    parsing: ParsingStrategy | None = None


JobStatus = Literal["queued", "running", "succeeded", "failed"]


@dataclass(slots=True)
class JobRecord:
    id: str
    spec: JobSpec
    status: JobStatus = "queued"
    attempts: int = 0
    result: dict[str, Any] | None = None
    error: str | None = None
    error_code: str | None = None
    error_status: int | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    @property
    def finished(self) -> bool:
        return self.status in ("succeeded", "failed")
