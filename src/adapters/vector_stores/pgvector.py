"""PostgreSQL with the pgvector extension: one table per index with an embedding and a full-text column.

The lexical ranking is PostgreSQL's ``ts_rank_cd``, which has no inverse document frequency: common words are
filtered out, but it ranks less sharply than the BM25 of the other stores.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from src.adapters.runtime.concurrency import run_all
from src.adapters.vector_stores.base import Calls, searchable_text, tokens
from src.core.errors import ConfigError, IndexingError, ProviderUnavailableError, SearchError
from src.core.types import DocumentRecord, RawHit, SearchRequest, SearchResult, known_fields
from src.ports.indexing import DocumentRegistry, IndexDoc, IndexSpec, IndexWriter, Searcher

if TYPE_CHECKING:
    from src.core.config import Settings

INDEX_TYPES = ("auto", "hnsw", "flat")
_NAME = re.compile(r"^[a-z0-9_-]{1,50}$")
#: pgvector indexes ``vector`` up to 2000 dimensions and the 16-bit ``halfvec`` up to 4000.
_VECTOR_LIMIT, _HALFVEC_LIMIT = 2000, 4000
_SCHEMA_LOCK = 7_203_114


def _table(name: str) -> str:
    if not _NAME.match(name):
        raise ConfigError(
            f"'{name}' cannot be a pgvector table: use a-z, 0-9, '-' and '_', at most 50 characters"
        )
    return f'"{name}"'


def _tsvector(text: str) -> str:
    """The value itself rather than ``to_tsvector``, whose parser cuts Devanagari words apart."""
    positions: dict[str, list[int]] = {}
    for position, token in enumerate(tokens(text)[:16_000], start=1):
        entry = positions.setdefault(token[:200], [])
        if len(entry) < 250:
            entry.append(position)
    return " ".join(f"'{t}':{','.join(map(str, p))}" for t, p in positions.items())


def _tsquery(text: str) -> str:
    return " | ".join(f"'{t[:200]}'" for t in dict.fromkeys(tokens(text)))


def _vector(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{v:.8g}" for v in values) + "]"


class PgVectorStore:
    """Implements all three store ports; they share nothing but the connection pool."""

    def __init__(self, settings: Settings) -> None:
        try:
            import asyncpg
        except ImportError as exc:
            raise ProviderUnavailableError(
                "VECTOR_STORE=pgvector needs: pip install 'ai-rag-info[pgvector]'"
            ) from exc
        self._dsn = settings.pgvector_dsn.get_secret_value()
        if not self._dsn:
            raise ConfigError("VECTOR_STORE=pgvector needs PGVECTOR_DSN")
        self._asyncpg: Any = asyncpg
        self._pool: Any = None
        self._pool_size = settings.pgvector_pool_size
        self._index_type = settings.vector_index_type
        self._ledger = _table(settings.es_index_registry)
        self._types: dict[str, str] = {}
        self._calls = Calls(
            "pgvector", settings.pgvector_pool_size, (asyncpg.PostgresError, asyncpg.InterfaceError, OSError)
        )
        self.writer: IndexWriter = self
        self.searcher: Searcher = self
        self.registry: DocumentRegistry = _Ledger(self)

    async def start(self) -> None:
        async with self._calls.request("connect"):
            self._pool = await self._asyncpg.create_pool(
                self._dsn, min_size=1, max_size=self._pool_size, command_timeout=60
            )

    async def ping(self) -> None:
        async with self._calls.request("ping"):
            await self._pool.fetchval("SELECT 1")

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()

    # --- writer ------------------------------------------------------------------------------
    async def ensure_indices(self, specs: Sequence[IndexSpec]) -> None:
        async with self._calls.request("ensure_index"), self._pool.acquire() as db, db.transaction():
            # replicas starting together would race on CREATE ... IF NOT EXISTS
            await db.execute("SELECT pg_advisory_xact_lock($1)", _SCHEMA_LOCK)
            await db.execute("CREATE EXTENSION IF NOT EXISTS vector")
            for spec in specs:
                if spec.dims is None:
                    await db.execute(
                        f"CREATE TABLE IF NOT EXISTS {_table(spec.name)} (collection text, source text, "
                        "completed_at bigint, record jsonb NOT NULL, PRIMARY KEY (collection, source))"
                    )
                else:
                    await self._ensure_chunks(db, spec, spec.dims)

    async def _ensure_chunks(self, db: Any, spec: IndexSpec, dims: int) -> None:
        table, kind = _table(spec.name), spec.vector_index_type or self._index_type
        if kind not in INDEX_TYPES:
            raise ConfigError(
                f"pgvector has no vector index type '{kind}'; use one of {', '.join(INDEX_TYPES)}"
            )
        if kind != "flat" and dims > _HALFVEC_LIMIT:
            raise ConfigError(
                f"pgvector cannot index {dims} dimensions (at most {_HALFVEC_LIMIT}): "
                "shorten the embeddings or set the index type to 'flat'"
            )
        column = "vector" if dims <= _VECTOR_LIMIT or kind == "flat" else "halfvec"
        await db.execute(
            f"CREATE TABLE IF NOT EXISTS {table} (id text PRIMARY KEY, source text NOT NULL, "
            f"document_id text NOT NULL, body jsonb NOT NULL, terms tsvector NOT NULL, "
            f"embedding {column}({dims}) NOT NULL)"
        )
        actual = await db.fetchrow(
            "SELECT t.typname, a.atttypmod FROM pg_attribute a JOIN pg_type t ON t.oid = a.atttypid "
            "WHERE a.attrelid = $1::regclass AND a.attname = 'embedding'",
            table,
        )
        if actual["atttypmod"] != dims:
            raise ConfigError(
                f"index '{spec.name}' stores {actual['atttypmod']}-dimensional vectors but its collection's "
                f"embedding model produces {dims}. Use a different index name."
            )
        self._types[spec.name] = actual["typname"]
        for suffix, definition in {
            "source": "(source)",
            "terms": "USING gin (terms)",
            **(
                {"embedding": f"USING hnsw (embedding {actual['typname']}_cosine_ops)"}
                if kind != "flat"
                else {}
            ),
        }.items():
            await db.execute(
                f"CREATE INDEX IF NOT EXISTS {_table(f'{spec.name}-{suffix}')} ON {table} {definition}"
            )

    async def write(self, index: str, docs: Sequence[IndexDoc]) -> None:
        rows = [
            (
                d.id,
                d.source["source"],
                d.source["document_id"],
                # jsonb cannot hold NUL, which PDF text layers sometimes contain
                json.dumps(
                    {k: v for k, v in d.source.items() if k != "content_vector"}, ensure_ascii=False
                ).replace("\\u0000", ""),
                _tsvector(searchable_text(d.source)),
                _vector(d.source["content_vector"]),
            )
            for d in docs
        ]
        async with self._calls.request("upsert", IndexingError), self._pool.acquire() as db, db.transaction():
            await db.executemany(
                f"INSERT INTO {_table(index)} (id, source, document_id, body, terms, embedding) "
                f"VALUES ($1, $2, $3, $4::jsonb, $5::text::tsvector, $6::text::{self._types[index]}) "
                "ON CONFLICT (id) DO UPDATE SET source = excluded.source, document_id = excluded.document_id, "
                "body = excluded.body, terms = excluded.terms, embedding = excluded.embedding",
                rows,
            )

    async def _delete(self, indices: Sequence[str], condition: str, *values: str) -> int:
        deleted = 0
        for index in indices:
            async with self._calls.request("delete", IndexingError):
                status = await self._pool.execute(f"DELETE FROM {_table(index)} WHERE {condition}", *values)
            deleted += int(status.rsplit(" ", 1)[-1])
        return deleted

    async def delete_other_generations(
        self, indices: Sequence[str], source: str, keep_document_id: str
    ) -> int:
        return await self._delete(indices, "source = $1 AND document_id <> $2", source, keep_document_id)

    async def delete_source(self, indices: Sequence[str], source: str) -> int:
        return await self._delete(indices, "source = $1", source)

    async def refresh(self, indices: Sequence[str]) -> None:
        """Nothing to do: committed rows are searchable."""

    # --- searcher ----------------------------------------------------------------------------
    async def search(self, requests: Sequence[SearchRequest]) -> list[SearchResult]:
        results = [SearchResult() for _ in requests]

        async def lexical(position: int, r: SearchRequest, query: str) -> None:
            sql = (
                f"SELECT id, body, ts_rank_cd(terms, q, 1) AS score FROM {_table(r.index)}, "
                "(SELECT $1::text::tsquery AS q) AS query "
                "WHERE terms @@ q AND ($3::text[] IS NULL OR source = ANY($3)) ORDER BY score DESC, id LIMIT $2"
            )
            async with self._calls.request("search", SearchError):
                rows = await self._pool.fetch(sql, query, r.size, list(r.sources) or None)
            results[position].lexical = [self._hit(r.index, row) for row in rows]

        async def vector(position: int, r: SearchRequest) -> None:
            kind, literal = self._types[r.index], _vector(r.vector or ())
            columns = f"id, body, 1 - (embedding <=> $1::text::{kind}) AS score"
            order = f"ORDER BY embedding <=> $1::text::{kind} LIMIT $2"
            async with (
                self._calls.request("search", SearchError),
                self._pool.acquire() as db,
                db.transaction(),
            ):
                if (
                    r.sources
                ):  # exact over the chosen documents: an ANN index filters only after it has searched
                    rows = await db.fetch(
                        f"WITH chosen AS MATERIALIZED (SELECT * FROM {_table(r.index)} WHERE source = ANY($3)) "
                        f"SELECT {columns} FROM chosen {order}",
                        literal,
                        r.size,
                        list(r.sources),
                    )
                else:
                    await db.execute(f"SET LOCAL hnsw.ef_search = {min(1000, max(r.size * 2, 50))}")
                    rows = await db.fetch(f"SELECT {columns} FROM {_table(r.index)} {order}", literal, r.size)
            results[position].vector = [self._hit(r.index, row) for row in rows]

        work = []
        for position, r in enumerate(requests):
            if r.text is not None and (query := _tsquery(r.text)):
                work.append(lexical(position, r, query))
            if r.vector is not None:
                work.append(vector(position, r))
        await run_all(work)
        return results

    @staticmethod
    def _hit(index: str, row: Any, score: float | None = None) -> RawHit:
        return RawHit(
            id=row["id"],
            index=index,
            score=float(row["score"] if score is None else score),
            source=json.loads(row["body"]),
        )

    async def fetch(self, indices: Sequence[str], chunk_ids: Sequence[str]) -> list[RawHit]:
        hits: list[RawHit] = []
        for index in indices if chunk_ids else ():
            async with self._calls.request("fetch", SearchError):
                rows = await self._pool.fetch(
                    f"SELECT id, body FROM {_table(index)} WHERE id = ANY($1)", list(chunk_ids)
                )
            hits += [self._hit(index, row, 0.0) for row in rows]
        return hits


class _Ledger:
    def __init__(self, store: PgVectorStore) -> None:
        self._store = store

    async def get(self, collection: str, source: str) -> DocumentRecord | None:
        s = self._store
        async with s._calls.request("registry_get"):
            record = await s._pool.fetchval(
                f"SELECT record FROM {s._ledger} WHERE collection = $1 AND source = $2", collection, source
            )
        return DocumentRecord(**known_fields(DocumentRecord, json.loads(record))) if record else None

    async def put(self, record: DocumentRecord) -> None:
        s = self._store
        async with s._calls.request("registry_put"):
            await s._pool.execute(
                f"INSERT INTO {s._ledger} (collection, source, completed_at, record) VALUES ($1, $2, $3, $4::jsonb) "
                "ON CONFLICT (collection, source) DO UPDATE SET completed_at = excluded.completed_at, "
                "record = excluded.record",
                record.collection,
                record.source,
                record.completed_at,
                json.dumps(asdict(record), ensure_ascii=False),
            )

    async def delete(self, collection: str, source: str) -> None:
        s = self._store
        async with s._calls.request("registry_delete"):
            await s._pool.execute(
                f"DELETE FROM {s._ledger} WHERE collection = $1 AND source = $2", collection, source
            )

    async def list(self, collection: str, *, limit: int, offset: int) -> tuple[list[DocumentRecord], int]:
        s = self._store
        async with s._calls.request("registry_list"):
            total = await s._pool.fetchval(
                f"SELECT count(*) FROM {s._ledger} WHERE collection = $1", collection
            )
            rows = await s._pool.fetch(
                f"SELECT record FROM {s._ledger} WHERE collection = $1 "
                "ORDER BY completed_at DESC, source LIMIT $2 OFFSET $3",
                collection,
                limit,
                offset,
            )
        return [
            DocumentRecord(**known_fields(DocumentRecord, json.loads(row["record"]))) for row in rows
        ], int(total)
