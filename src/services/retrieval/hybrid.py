"""Hybrid, vector or keyword retrieval over any number of collections and content kinds.

Produces *candidates* - fused, best first, per query variant. Merging the variants, reranking and
the final cut happen in :class:`~src.services.retrieval.pipeline.RetrievalPipeline`.

All searches for all query variants, collections and kinds go out in **one** round
trip to the vector store, and all query vectors in one embedding call per embedding model - the dominant cost of a
naive implementation is serial network latency, not compute.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.adapters.models.registry import ModelRegistry
from src.core.errors import InvalidRequestError
from src.core.kinds import parse_kinds
from src.core.specs import CollectionSpec, RagConfig
from src.core.types import (
    CONTENT_KINDS,
    ContentKind,
    RawHit,
    RetrievalScope,
    RetrievedDocument,
    SearchMode,
    SearchRequest,
)
from src.ports.indexing import Searcher

if TYPE_CHECKING:
    from src.core.config import Settings

RRF_K = 60
CROSS_REFERENCE_DISCOUNT = 0.7
MAX_SIBLINGS, MAX_ADJACENT = 5, 3


def _by_rank(hits: list[RawHit]) -> dict[str, float]:
    """Reciprocal Rank Fusion: only the order counts, so the two scales need not be comparable."""
    return {hit.id: 1.0 / (RRF_K + rank) for rank, hit in enumerate(hits, start=1)}


def _by_score(hits: list[RawHit]) -> dict[str, float]:
    """Scores scaled so that the best hit is 1: a clear winner stays one, unlike with ranks. Scaled to the
    maximum and not to the range, which would push the last hit to 0 however good it is."""
    best = max((h.score for h in hits), default=0.0)
    return {h.id: max(h.score, 0.0) / best if best > 0 else 0.0 for h in hits}


@dataclass(frozen=True, slots=True)
class _Target:
    collection: CollectionSpec
    kind: ContentKind
    index: str


class HybridRetriever:
    def __init__(
        self,
        *,
        searcher: Searcher,
        models: ModelRegistry,
        config: RagConfig,
        settings: Settings,
    ) -> None:
        self._searcher = searcher
        self._models = models
        self._config = config
        self._alpha = settings.hybrid_alpha
        self._mode: SearchMode = settings.retrieval_mode
        self._fusion = settings.fusion
        self._top_k = settings.retriever_top_k
        self._cross_references = settings.enable_cross_references

    # --- scope -----------------------------------------------------------------------------
    def resolve_scope(
        self,
        collections: Sequence[str] | None,
        kinds: Sequence[str] | None = None,
        sources: Sequence[str] | None = None,
        mode: SearchMode | None = None,
        top_k: int | None = None,
    ) -> RetrievalScope:
        names = tuple(dict.fromkeys(collections)) if collections else (self._config.default_collection,)
        for name in names:
            self._config.collection(name)  # raises NotFoundError for unknown names
        requested = parse_kinds(kinds)
        selected: tuple[ContentKind, ...] = requested or CONTENT_KINDS
        for name in names:
            unsupported = [k for k in (requested or ()) if k not in self._config.collection(name).kinds]
            if unsupported:
                raise InvalidRequestError(f"collection '{name}' does not index {unsupported}")
        return RetrievalScope(
            collections=names, kinds=selected, sources=tuple(sources or ()), mode=mode, top_k=top_k
        )

    def _targets(self, scope: RetrievalScope) -> list[_Target]:
        targets = []
        for name in scope.collections:
            spec = self._config.collection(name)
            for kind in scope.kinds:
                if kind in spec.kinds:
                    targets.append(_Target(spec, kind, spec.index_name(kind)))
        return targets

    # --- retrieval -------------------------------------------------------------------------
    async def retrieve_many(
        self, queries: Sequence[str], scope: RetrievalScope
    ) -> list[list[RetrievedDocument]]:
        targets = self._targets(scope)
        if not targets:
            raise InvalidRequestError("the selected collections index none of the requested content kinds")
        mode = scope.mode or self._mode
        vectors = await self._embed(queries, targets) if mode != "keyword" else {}
        size = max(scope.top_k or 0, self._top_k) * 3
        requests = [
            SearchRequest(
                index=target.index,
                text=query if mode != "vector" else None,
                vector=tuple(vectors[target.collection.embedding_model][i]) if vectors else None,
                size=size,
                sources=scope.sources,
            )
            for i, query in enumerate(queries)
            for target in targets
        ]
        results = await self._searcher.search(requests)

        per_query: list[list[RetrievedDocument]] = [[] for _ in queries]
        for position, result in enumerate(results):
            query_index, target = divmod(position, len(targets))
            per_query[query_index].extend(self._fuse(targets[target], result.lexical, result.vector))

        if self._cross_references:
            related = await self._related(per_query, targets)
            for query_index, docs in enumerate(related):
                per_query[query_index].extend(docs)

        return [sorted(docs, key=lambda d: d.score, reverse=True) for docs in per_query]

    async def _embed(self, queries: Sequence[str], targets: list[_Target]) -> dict[str, list[list[float]]]:
        names = sorted({t.collection.embedding_model for t in targets})
        vectors = await asyncio.gather(
            *(self._models.embedder(n).embed_queries(list(queries)) for n in names)
        )
        return dict(zip(names, vectors, strict=True))

    def _fuse(self, target: _Target, lexical: list[RawHit], vector: list[RawHit]) -> list[RetrievedDocument]:
        """Merge the two ranked lists into one score, weighted by ``alpha``. A list that was not asked for
        (vector or keyword mode) is empty; the other one then counts in full."""
        score_list = _by_rank if self._fusion == "rrf" else _by_score
        scores = {"lexical": score_list(lexical), "vector": score_list(vector)}
        alpha = self._alpha if lexical and vector else (1.0 if lexical else 0.0)
        documents = []
        for hit in {h.id: h for h in (*vector, *lexical)}.values():
            parts = {name: found.get(hit.id, 0.0) for name, found in scores.items()}
            doc = self._to_document(hit, target, alpha * parts["lexical"] + (1 - alpha) * parts["vector"])
            doc.metadata["score_breakdown"] = parts
            documents.append(doc)
        return documents

    @staticmethod
    def _to_document(hit: RawHit, target: _Target, score: float) -> RetrievedDocument:
        src = hit.source
        metadata = {
            **(src.get("metadata") or {}),
            "language": src.get("language"),
            "keywords": src.get("keywords") or [],
            "source": src.get("source"),
            "page": src.get("page"),
            "chunk_id": src.get("chunk_id"),
            "document_id": src.get("document_id"),
            "sibling_chunk_ids": src.get("sibling_chunk_ids") or [],
            "adjacent_chunk_ids": src.get("adjacent_chunk_ids") or [],
            "content_type": src.get("content_type"),
            "has_table_on_page": src.get("has_table_on_page", False),
            "has_image_on_page": src.get("has_image_on_page", False),
            "collection": target.collection.name,
        }
        return RetrievedDocument(
            content=src.get("content", ""),
            metadata=metadata,
            score=score,
            collection=target.collection.name,
            kind=target.kind,
            index=hit.index,
        )

    async def _related(
        self, per_query: list[list[RetrievedDocument]], targets: list[_Target]
    ) -> list[list[RetrievedDocument]]:
        """Pull in neighbouring chunks (same page, adjacent pages) of what was found.

        A neighbour scores a fixed fraction of the best hit that points at it, so context
        supports - and never outranks - direct matches.
        """
        by_index = {t.index: t for t in targets}
        indices_of: dict[str, list[str]] = defaultdict(list)  # only kinds inside the requested scope
        for target in targets:
            indices_of[target.collection.name].append(target.index)
        wanted: dict[str, dict[str, float]] = defaultdict(dict)  # collection -> chunk_id -> parent score
        per_query_ids: list[list[tuple[str, str, float]]] = []
        for docs in per_query:
            have = {d.metadata.get("chunk_id") for d in docs}
            siblings: dict[tuple[str, str], float] = {}
            adjacent: dict[tuple[str, str], float] = {}
            for doc in docs:
                for chunk_id in doc.metadata.get("sibling_chunk_ids", []):
                    if chunk_id not in have:
                        key = (doc.collection, chunk_id)
                        siblings[key] = max(siblings.get(key, 0.0), doc.score)
                for chunk_id in doc.metadata.get("adjacent_chunk_ids", []):
                    if chunk_id not in have:
                        key = (doc.collection, chunk_id)
                        adjacent[key] = max(adjacent.get(key, 0.0), doc.score)
            chosen = [
                (*key, score)
                for table, limit in ((siblings, MAX_SIBLINGS), (adjacent, MAX_ADJACENT))
                for key, score in sorted(table.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
            ]
            per_query_ids.append(chosen)
            for collection, chunk_id, score in chosen:
                wanted[collection][chunk_id] = max(wanted[collection].get(chunk_id, 0.0), score)

        async def fetch(collection: str) -> tuple[str, list[RawHit]]:
            return collection, await self._searcher.fetch(indices_of[collection], sorted(wanted[collection]))

        fetched = dict(await asyncio.gather(*(fetch(c) for c in wanted))) if wanted else {}
        lookup = {(c, h.source.get("chunk_id")): h for c, hits in fetched.items() for h in hits}
        out: list[list[RetrievedDocument]] = []
        for chosen in per_query_ids:
            docs = []
            for collection, chunk_id, parent_score in chosen:
                hit = lookup.get((collection, chunk_id))
                if hit is None:
                    continue
                doc = self._to_document(hit, by_index[hit.index], parent_score * CROSS_REFERENCE_DISCOUNT)
                doc.metadata["is_cross_reference"] = True
                docs.append(doc)
            out.append(docs)
        return out
