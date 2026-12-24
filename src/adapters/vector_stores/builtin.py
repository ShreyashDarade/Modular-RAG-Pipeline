from __future__ import annotations

from typing import TYPE_CHECKING

from src.ports.indexing import VectorStore
from src.ports.registry import Registries

if TYPE_CHECKING:
    from src.core.config import Settings

#: Accepted values of VECTOR_INDEX_TYPE. pgvector supports only auto, hnsw and flat.
VECTOR_INDEX_TYPES = ("auto", "hnsw", "int8_hnsw", "bbq_hnsw", "flat")


# imported on use, so that only the client library of the selected database is needed
def _elasticsearch(settings: Settings) -> VectorStore:
    from src.adapters.vector_stores.elasticsearch import ElasticsearchStore

    return ElasticsearchStore(settings)


def _qdrant(settings: Settings) -> VectorStore:
    from src.adapters.vector_stores.qdrant import QdrantStore

    return QdrantStore(settings)


def _pgvector(settings: Settings) -> VectorStore:
    from src.adapters.vector_stores.pgvector import PgVectorStore

    return PgVectorStore(settings)


def register_builtin_stores(registries: Registries) -> None:
    registries.vector_stores.register("elasticsearch", _elasticsearch)
    registries.vector_stores.register("qdrant", _qdrant)
    registries.vector_stores.register("pgvector", _pgvector)
