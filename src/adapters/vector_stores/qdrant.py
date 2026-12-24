"""Qdrant: one collection per index with a dense vector and a sparse BM25 vector (IDF applied by the server).

``QDRANT_URL`` connects to a server or Qdrant Cloud; ``QDRANT_PATH`` runs Qdrant embedded in this process, which
needs no server but allows only one process - for development.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from src.adapters.runtime.concurrency import run_all
from src.adapters.vector_stores.base import Calls, document_weights, query_weights, searchable_text
from src.core.errors import ConfigError, IndexingError, ProviderUnavailableError, SearchError
from src.core.types import DocumentRecord, RawHit, SearchRequest, SearchResult, known_fields
from src.ports.indexing import DocumentRegistry, IndexDoc, IndexSpec, IndexWriter, Searcher

if TYPE_CHECKING:
    from src.core.config import Settings

INDEX_TYPES = ("auto", "hnsw", "int8_hnsw", "bbq_hnsw", "flat")
_DENSE, _SPARSE = "dense", "lexical"
_BATCH = 256


def _point_id(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_OID, key))


class QdrantStore:
    """Implements all three store ports; they share nothing but the client."""

    def __init__(self, settings: Settings) -> None:
        try:
            from qdrant_client import AsyncQdrantClient, models
            from qdrant_client.common.client_exceptions import QdrantException
            from qdrant_client.http.exceptions import ApiException
        except ImportError as exc:
            raise ProviderUnavailableError(
                "VECTOR_STORE=qdrant needs: pip install 'ai-rag-info[qdrant]'"
            ) from exc
        if bool(settings.qdrant_url) == bool(settings.qdrant_path):
            raise ConfigError("VECTOR_STORE=qdrant needs either QDRANT_URL or QDRANT_PATH")
        self._models: Any = models
        self._embedded = bool(settings.qdrant_path)
        key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        self._client = (
            AsyncQdrantClient(path=settings.qdrant_path)
            if self._embedded
            else AsyncQdrantClient(url=settings.qdrant_url, api_key=key, timeout=60)
        )
        self._ledger = settings.es_index_registry
        self._index_type = settings.vector_index_type
        self._replicas = settings.es_number_of_replicas + 1
        self._shards = settings.es_number_of_shards
        # the embedded mode raises plain ValueErrors where the server answers with an API error
        self._calls = Calls(
            "qdrant", settings.es_max_concurrency, (ApiException, QdrantException, ValueError, OSError)
        )
        self.writer: IndexWriter = self
        self.searcher: Searcher = self
        self.registry: DocumentRegistry = _Ledger(self)

    async def start(self) -> None:
        await self.ping()

    async def ping(self) -> None:
        async with self._calls.request("ping"):
            await self._client.get_collections()

    async def close(self) -> None:
        await self._client.close()

    # --- writer ------------------------------------------------------------------------------
    async def ensure_indices(self, specs: Sequence[IndexSpec]) -> None:
        for spec in specs:
            async with self._calls.request("ensure_index"):
                if not await self._client.collection_exists(spec.name):
                    await self._create(spec)
                elif spec.dims is not None:
                    info = await self._client.get_collection(spec.name)
                    vectors: Any = info.config.params.vectors
                    actual = vectors[_DENSE].size
                    if actual != spec.dims:
                        raise ConfigError(
                            f"index '{spec.name}' stores {actual}-dimensional vectors but its collection's "
                            f"embedding model produces {spec.dims}. Use a different index name."
                        )

    async def _create(self, spec: IndexSpec) -> None:
        m = self._models
        kind = spec.vector_index_type or self._index_type
        if kind not in INDEX_TYPES:
            raise ConfigError(
                f"qdrant has no vector index type '{kind}'; use one of {', '.join(INDEX_TYPES)}"
            )
        quantization = {
            "auto": m.ScalarQuantization(
                scalar=m.ScalarQuantizationConfig(type=m.ScalarType.INT8, always_ram=True)
            ),
            "int8_hnsw": m.ScalarQuantization(
                scalar=m.ScalarQuantizationConfig(type=m.ScalarType.INT8, always_ram=True)
            ),
            "bbq_hnsw": m.BinaryQuantization(binary=m.BinaryQuantizationConfig(always_ram=True)),
        }.get(kind)
        dense = (
            {} if spec.dims is None else {_DENSE: m.VectorParams(size=spec.dims, distance=m.Distance.COSINE)}
        )
        try:
            await self._client.create_collection(
                spec.name,
                vectors_config=dense,
                sparse_vectors_config=None
                if spec.dims is None
                else {_SPARSE: m.SparseVectorParams(modifier=m.Modifier.IDF)},
                quantization_config=quantization if spec.dims is not None else None,
                hnsw_config=m.HnswConfigDiff(m=0) if kind == "flat" else None,
                shard_number=spec.shards or self._shards,
                replication_factor=self._replicas if spec.replicas is None else spec.replicas + 1,
            )
        except Exception:
            if not await self._client.collection_exists(spec.name):  # else: lost a race with another replica
                raise
        if self._embedded:
            return  # the embedded mode scans; it has no payload indexes
        for field in ("source", "document_id", "chunk_id") if spec.dims is not None else ("collection",):
            await self._client.create_payload_index(spec.name, field, m.PayloadSchemaType.KEYWORD)

    async def write(self, index: str, docs: Sequence[IndexDoc]) -> None:
        m = self._models
        points = []
        for doc in docs:
            payload = {k: v for k, v in doc.source.items() if k != "content_vector"}
            weights = document_weights(searchable_text(doc.source))
            sparse = m.SparseVector(indices=list(weights), values=list(weights.values()))
            points.append(
                m.PointStruct(
                    id=_point_id(doc.id),
                    vector={_DENSE: doc.source["content_vector"], _SPARSE: sparse},
                    payload=payload,
                )
            )
        for i in range(0, len(points), _BATCH):
            async with self._calls.request("upsert", IndexingError):
                await self._client.upsert(index, points[i : i + _BATCH], wait=True)

    def _match(self, field: str, values: Sequence[str]) -> Any:
        return self._models.FieldCondition(key=field, match=self._models.MatchAny(any=list(values)))

    async def _delete(self, indices: Sequence[str], selected: Any) -> int:
        deleted = 0
        for index in indices:
            async with self._calls.request("delete", IndexingError):
                count = (await self._client.count(index, count_filter=selected, exact=True)).count
                if count:
                    await self._client.delete(
                        index, points_selector=self._models.FilterSelector(filter=selected), wait=True
                    )
                deleted += count
        return deleted

    async def delete_other_generations(
        self, indices: Sequence[str], source: str, keep_document_id: str
    ) -> int:
        return await self._delete(
            indices,
            self._models.Filter(
                must=[self._match("source", [source])],
                must_not=[self._match("document_id", [keep_document_id])],
            ),
        )

    async def delete_source(self, indices: Sequence[str], source: str) -> int:
        return await self._delete(indices, self._models.Filter(must=[self._match("source", [source])]))

    async def refresh(self, indices: Sequence[str]) -> None:
        """Nothing to do: writes wait until they are applied, and applied points are searchable."""

    # --- searcher ----------------------------------------------------------------------------
    async def search(self, requests: Sequence[SearchRequest]) -> list[SearchResult]:
        m = self._models
        by_index: dict[str, list[tuple[int, str, Any]]] = defaultdict(list)
        for position, r in enumerate(requests):
            selected = m.Filter(must=[self._match("source", r.sources)]) if r.sources else None
            common = {"filter": selected, "limit": r.size, "with_payload": True}
            if r.text is not None and (weights := query_weights(r.text)):
                sparse = m.SparseVector(indices=list(weights), values=list(weights.values()))
                query = m.QueryRequest(query=m.NearestQuery(nearest=sparse), using=_SPARSE, **common)
                by_index[r.index].append((position, "lexical", query))
            if r.vector is not None:
                query = m.QueryRequest(query=m.NearestQuery(nearest=list(r.vector)), using=_DENSE, **common)
                by_index[r.index].append((position, "vector", query))
        results = [SearchResult() for _ in requests]

        async def run(index: str, entries: list[tuple[int, str, Any]]) -> None:
            async with self._calls.request("search", SearchError):
                answers = await self._client.query_batch_points(index, [q for _, _, q in entries])
            for (position, which, _), answer in zip(entries, answers, strict=True):
                setattr(results[position], which, [self._hit(index, p, p.score) for p in answer.points])

        await run_all(run(index, entries) for index, entries in by_index.items())
        return results

    @staticmethod
    def _hit(index: str, point: Any, score: float) -> RawHit:
        return RawHit(
            id=point.payload["chunk_id"], index=index, score=float(score), source=dict(point.payload)
        )

    async def fetch(self, indices: Sequence[str], chunk_ids: Sequence[str]) -> list[RawHit]:
        ids: list[Any] = [_point_id(c) for c in chunk_ids]
        if not ids:
            return []
        hits: list[RawHit] = []
        for index in indices:
            async with self._calls.request("fetch", SearchError):
                points = await self._client.retrieve(index, ids=ids, with_payload=True)
            hits += [self._hit(index, p, 0.0) for p in points]
        return hits


class _Ledger:
    """The ingestion ledger: a collection of payloads without vectors."""

    def __init__(self, store: QdrantStore) -> None:
        self._store = store

    @staticmethod
    def _id(collection: str, source: str) -> str:
        return _point_id(f"{collection}\x1f{source}")

    async def get(self, collection: str, source: str) -> DocumentRecord | None:
        s = self._store
        async with s._calls.request("registry_get"):
            found = await s._client.retrieve(s._ledger, ids=[self._id(collection, source)], with_payload=True)
        return DocumentRecord(**known_fields(DocumentRecord, (found[0].payload or {}))) if found else None

    async def put(self, record: DocumentRecord) -> None:
        s = self._store
        point = s._models.PointStruct(
            id=self._id(record.collection, record.source), vector={}, payload=asdict(record)
        )
        async with s._calls.request("registry_put"):
            await s._client.upsert(s._ledger, [point], wait=True)

    async def delete(self, collection: str, source: str) -> None:
        s = self._store
        async with s._calls.request("registry_delete"):
            await s._client.delete(s._ledger, points_selector=[self._id(collection, source)], wait=True)

    async def list(self, collection: str, *, limit: int, offset: int) -> tuple[list[DocumentRecord], int]:
        """Newest first. Qdrant cannot skip rows in a sorted scroll, so the collection's entries are read and
        sorted here: fine for a ledger of tens of thousands of documents."""
        s = self._store
        selected = s._models.Filter(must=[s._match("collection", [collection])])
        records: list[DocumentRecord] = []
        cursor: Any = None
        while True:
            async with s._calls.request("registry_list"):
                points, cursor = await s._client.scroll(
                    s._ledger, scroll_filter=selected, limit=1000, offset=cursor, with_payload=True
                )
            records += [DocumentRecord(**known_fields(DocumentRecord, (p.payload or {}))) for p in points]
            if cursor is None:
                break
        records.sort(key=lambda r: (-r.completed_at, r.source))
        return records[offset : offset + limit], len(records)
