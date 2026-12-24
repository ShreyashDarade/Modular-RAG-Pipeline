"""Chunking strategies, chosen per collection (``[collections.x.chunker] name``) or per upload (``chunker``).

=============  ==================================================================================
``auto``       looks at the text: headings -> ``markdown``, prose -> ``sentence``, else ``recursive``
``recursive``  paragraph, line, sentence and word boundaries, in that order of preference
``sentence``   whole sentences only, overlapping by whole sentences
``markdown``   one section per heading; every chunk starts with its heading path
``topic``      cuts where the vocabulary changes, so a chunk stays on one subject
``page``       a page or section stays in one piece (up to four times ``chunk_size``)
=============  ==================================================================================

Text is never dropped for being short: a small piece is merged into its neighbour, and a short document is
one chunk. Tables are split between rows by :func:`split_table`, whatever the strategy.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ports.parsing import ChunkDraft, Chunker
from src.ports.registry import Registries

if TYPE_CHECKING:
    from src.core.specs import ChunkerSpec

#: Sentence ends, including the Devanagari danda. The text keeps its punctuation.
_SENTENCE_END = re.compile(r"(?<=[.!?।॥])\s+|\n{2,}")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_TOKEN_PATTERN = r"(?u)[\wऀ-ॿ]{2,}"
PAGE_FACTOR = 4


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]


class BaseChunker:
    """Subclasses implement :meth:`pieces`; merging and numbering are the same for all."""

    def __init__(self, spec: ChunkerSpec) -> None:
        self.size = spec.chunk_size
        self.overlap = spec.chunk_overlap
        self.minimum = min(spec.min_chunk_size, spec.chunk_size // 2)
        self._recursive = RecursiveCharacterTextSplitter(
            chunk_size=spec.chunk_size,
            chunk_overlap=spec.chunk_overlap,
            separators=["\n\n", "\n", "। ", ". ", "? ", "! ", "; ", ", ", " ", ""],
            length_function=len,
            # keep sentence punctuation with the sentence it ends, not at the start of the next chunk
            keep_separator="end",
        )

    def pieces(self, text: str) -> list[str]:
        raise NotImplementedError

    def split(self, text: str) -> list[ChunkDraft]:
        if not text.strip():
            return []
        merged: list[str] = []
        for piece in (p.strip() for p in self.pieces(text)):
            if not piece:
                continue
            if merged and min(len(piece), len(merged[-1])) < self.minimum:
                merged[-1] = f"{merged[-1]}\n{piece}"
            else:
                merged.append(piece)
        return [ChunkDraft(content=p, index=i, total=len(merged)) for i, p in enumerate(merged)]

    def pack(self, parts: Sequence[str], separator: str = " ") -> list[str]:
        """Join whole parts into chunks of up to ``size``, repeating trailing parts worth ``overlap``."""
        chunks: list[str] = []
        current: list[str] = []
        fresh = 0  # parts in `current` that are not overlap from the previous chunk
        for part in parts:
            for unit in [part] if len(part) <= self.size else self._recursive.split_text(part):
                if fresh and len(separator.join([*current, unit])) > self.size:
                    chunks.append(separator.join(current))
                    kept: list[str] = []
                    while current and len(separator.join([current[-1], *kept])) <= self.overlap:
                        kept.insert(0, current.pop())
                    current, fresh = kept, 0
                    if len(separator.join([*current, unit])) > self.size:
                        current = []
                current.append(unit)
                fresh += 1
        if fresh:
            chunks.append(separator.join(current))
        return chunks


class RecursiveChunker(BaseChunker):
    def pieces(self, text: str) -> list[str]:
        return self._recursive.split_text(text)


class SentenceChunker(BaseChunker):
    def pieces(self, text: str) -> list[str]:
        return self.pack(sentences(text))


class PageChunker(BaseChunker):
    def pieces(self, text: str) -> list[str]:
        limit = self.size * PAGE_FACTOR
        if len(text) <= limit:
            return [text]
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=limit, chunk_overlap=self.overlap, keep_separator="end"
        )
        return splitter.split_text(text)


class MarkdownChunker(BaseChunker):
    def pieces(self, text: str) -> list[str]:
        chunks: list[str] = []
        for path, body in self._sections(text):
            title = " > ".join(path)
            if not body:
                continue
            for piece in self._recursive.split_text(body):
                chunks.append(f"{title}\n{piece}" if title else piece)
        return chunks or self._recursive.split_text(text)

    def split(self, text: str) -> list[ChunkDraft]:
        # sections are not merged into each other: a chunk must stay under the heading it names
        found = [p.strip() for p in self.pieces(text) if p.strip()]
        return [ChunkDraft(content=p, index=i, total=len(found)) for i, p in enumerate(found)]

    @staticmethod
    def _sections(text: str) -> list[tuple[list[str], str]]:
        sections: list[tuple[list[str], str]] = []
        path: list[tuple[int, str]] = []
        lines: list[str] = []
        fenced = False
        for line in text.splitlines():
            if line.lstrip().startswith(("```", "~~~")):
                fenced = not fenced
            heading = None if fenced else _HEADING.match(line)
            if heading is None:
                lines.append(line)
                continue
            sections.append(([t for _, t in path], "\n".join(lines).strip()))
            lines = []
            level = len(heading[1])
            path = [(n, t) for n, t in path if n < level] + [(level, heading[2])]
        sections.append(([t for _, t in path], "\n".join(lines).strip()))
        return sections


class TopicChunker(BaseChunker):
    """Compares the vocabulary (TF-IDF) of neighbouring sentence windows and cuts at the clearest drops in
    similarity. It needs no model, so it costs neither money nor latency."""

    WINDOW = 3

    def pieces(self, text: str) -> list[str]:
        parts = sentences(text)
        if len(parts) <= self.WINDOW * 2:
            return self.pack(parts)
        cuts = self._cuts(parts)
        chunks: list[str] = []
        for start, end in pairwise([0, *cuts, len(parts)]):
            chunks.extend(self.pack(parts[start:end]))
        return chunks

    def _cuts(self, parts: list[str]) -> list[int]:
        from sklearn.feature_extraction.text import TfidfVectorizer

        try:
            matrix = TfidfVectorizer(token_pattern=_TOKEN_PATTERN, sublinear_tf=True).fit_transform(parts)
        except ValueError:  # no words at all
            return []
        gaps = range(1, len(parts))
        scores: list[float] = []
        for gap in gaps:
            left = matrix[max(0, gap - self.WINDOW) : gap].sum(axis=0)
            right = matrix[gap : gap + self.WINDOW].sum(axis=0)
            norm = float((left @ left.T).item() * (right @ right.T).item()) ** 0.5
            scores.append(float((left @ right.T).item()) / norm if norm else 0.0)
        mean = sum(scores) / len(scores)
        deviation = (sum((s - mean) ** 2 for s in scores) / len(scores)) ** 0.5
        cuts: list[int] = []
        for i, gap in enumerate(gaps):
            is_minimum = scores[i] == min(scores[max(0, i - 1) : i + 2])
            if is_minimum and scores[i] < mean - deviation / 2 and gap - (cuts[-1] if cuts else 0) >= 2:
                cuts.append(gap)
        return cuts


class AutoChunker:
    def __init__(self, spec: ChunkerSpec) -> None:
        self._markdown = MarkdownChunker(spec)
        self._sentence = SentenceChunker(spec)
        self._recursive = RecursiveChunker(spec)

    def split(self, text: str) -> list[ChunkDraft]:
        lines = [line for line in text.splitlines() if line.strip()]
        if any(_HEADING.match(line) for line in lines):
            return self._markdown.split(text)
        found = sentences(text)
        # prose has sentences of ordinary length; lists, code and forms do not
        if len(found) >= 3 and sum(map(len, found)) / len(found) <= 300 and len(lines) <= len(found) * 3:
            return self._sentence.split(text)
        return self._recursive.split(text)


def split_table(markdown: str, size: int) -> list[ChunkDraft]:
    """Split a markdown table between rows and repeat its header, so every chunk can be read on its own."""
    lines = markdown.strip().splitlines()
    if len(markdown) <= size or len(lines) <= 3:
        return [ChunkDraft(markdown.strip(), 0, 1)] if markdown.strip() else []
    head = "\n".join(lines[:2])
    blocks: list[list[str]] = [[]]
    length = len(head)
    for row in lines[2:]:
        if blocks[-1] and length + len(row) + 1 > size:
            blocks.append([])
            length = len(head)
        blocks[-1].append(row)
        length += len(row) + 1
    return [ChunkDraft("\n".join([head, *rows]), i, len(blocks)) for i, rows in enumerate(blocks)]


def register_builtin_chunkers(registries: Registries) -> None:
    chunkers: dict[str, Callable[[ChunkerSpec], Chunker]] = {
        "auto": AutoChunker,
        "recursive": RecursiveChunker,
        "sentence": SentenceChunker,
        "markdown": MarkdownChunker,
        "topic": TopicChunker,
        "page": PageChunker,
    }
    for name, chunker in chunkers.items():
        registries.chunkers.register(name, chunker)
