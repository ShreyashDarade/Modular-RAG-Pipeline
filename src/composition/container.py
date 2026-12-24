"""Composition root: the only module that knows which concrete class implements which port.

Everything else receives its collaborators through constructors, so any component can be
replaced - by configuration, by a plug-in, or by a fake in a test - without touching its users.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from src.adapters.models.registry import ModelRegistry
from src.adapters.parsing.registry import ParserSet
from src.adapters.runtime.cache import CachedCall, CorpusVersion
from src.composition.bootstrap import build_registries
from src.core.config import Settings, load_rag_config
from src.core.errors import ConfigError, InvalidRequestError
from src.core.logger import logger
from src.core.specs import RagConfig
from src.core.types import JobSpec
from src.ports.indexing import IndexSpec, VectorStore
from src.ports.registry import Registries
from src.ports.retrieval import Reranker
from src.ports.runtime import Cache, ConversationStore, JobBackend, RateLimiter
from src.ports.tools import ToolProvider
from src.services.chat.answer import AnswerService
from src.services.chat.service import ChatService
from src.services.ingestion.documents import DocumentService
from src.services.ingestion.service import IngestionService
from src.services.ingestion.storage import DataStore
from src.services.prompts.answer import PromptStyles
from src.services.retrieval.hybrid import HybridRetriever
from src.services.retrieval.pipeline import RetrievalPipeline

if TYPE_CHECKING:
    from src.services.ingestion.watcher import DataDirectoryWatcher

Role = Literal["api", "worker", "cli", "mcp"]


@dataclass
class Container:
    settings: Settings
    role: Role
    config: RagConfig
    registries: Registries
    cache: Cache
    corpus: CorpusVersion
    models: ModelRegistry
    vectors: VectorStore
    styles: PromptStyles
    tools: ToolProvider | None
    jobs: JobBackend
    conversations: ConversationStore
    reranker: Reranker
    retrieval: RetrievalPipeline
    answers: AnswerService
    chat: ChatService
    documents: DocumentService
    store: DataStore
    parsers: ParserSet
    rate_limiter: RateLimiter | None
    ingestion: IngestionService | None = None
    watchers: list[DataDirectoryWatcher] = field(default_factory=list)
    _closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)

    # --- construction ----------------------------------------------------------------------
    @classmethod
    async def build(
        cls,
        settings: Settings,
        *,
        role: Role,
        with_ingestion: bool | None = None,
        registries: Registries | None = None,
        config: RagConfig | None = None,
    ) -> Container:
        registries = registries or build_registries(settings)
        config = config or load_rag_config(settings)
        cache = registries.caches.create(settings.cache_backend, settings)
        corpus = CorpusVersion(cache, settle_seconds=settings.search_settle_seconds)
        models = ModelRegistry(config, settings, registries, query_cache=cache)

        vectors = registries.vector_stores.create(settings.vector_store, settings)
        styles = PromptStyles(config.prompt_style, config.prompt_styles)
        tools: ToolProvider | None = None
        if config.mcp_servers:
            from src.adapters.mcp_client.provider import McpToolProvider

            tools = McpToolProvider(config.mcp_servers, max_result_chars=settings.tool_result_max_chars)

        expander = registries.query_expanders.create(
            config.query_expander, settings, models.chat(config.utility_model), cache
        )
        reranker_spec = config.reranker_spec()
        reranker = registries.rerankers.create(
            reranker_spec.provider, config.reranker, reranker_spec, settings
        )
        retriever = HybridRetriever(
            searcher=vectors.searcher, models=models, config=config, settings=settings
        )
        retrieval = RetrievalPipeline(
            expander=expander,
            retriever=retriever,
            reranker=reranker,
            cache=CachedCall(cache, "retrieval"),
            corpus=corpus,
            settings=settings,
            fingerprint=f"{config.query_expander}/{config.utility_model}/{reranker_spec.model_dump_json()}",
        )
        answers = AnswerService(
            retrieval=retrieval, models=models, styles=styles, tools=tools, settings=settings
        )
        conversations = registries.conversation_stores.create(settings.chat_store, settings)
        chat = ChatService(
            answers=answers,
            models=models,
            store=conversations,
            utility_model=config.utility_model,
            settings=settings,
        )
        jobs = registries.job_backends.create(settings.ingest_backend, settings)
        documents = DocumentService(
            config=config,
            writer=vectors.writer,
            registry=vectors.registry,
            lock=jobs.lock,
            on_change=corpus.bump,
        )
        limiter = (
            registries.rate_limiters.create(settings.rate_limit_backend, settings)
            if role == "api" and settings.rate_limit_per_minute > 0
            else None
        )
        container = cls(
            settings=settings,
            role=role,
            config=config,
            registries=registries,
            cache=cache,
            corpus=corpus,
            models=models,
            vectors=vectors,
            styles=styles,
            tools=tools,
            jobs=jobs,
            conversations=conversations,
            reranker=reranker,
            retrieval=retrieval,
            answers=answers,
            chat=chat,
            documents=documents,
            store=DataStore(settings.data_dir, settings.max_upload_bytes),
            parsers=ParserSet(registries, settings),
            rate_limiter=limiter,
        )
        container._closers = [
            *(c.close for c in (cache, conversations, jobs, reranker)),
            *([limiter.close] if limiter else []),
            *([tools.close] if tools else []),
            vectors.close,
        ]
        wants_ingestion = (
            with_ingestion
            if with_ingestion is not None
            else (role == "worker" or (role == "api" and settings.ingest_embedded_worker))
        )
        if wants_ingestion:
            container.ingestion = container._build_ingestion()
        return container

    def _build_ingestion(self) -> IngestionService:
        # imported here: pulls in scikit-learn / the parsing stack, which API-only images omit
        try:
            from src.adapters.chunking.keywords import KeywordExtractor
            from src.adapters.chunking.strategies import split_table
        except ImportError as exc:
            raise ConfigError(
                "this process is configured to run ingestion but the worker dependencies are not installed: "
                "pip install 'ai-rag-info[worker]', or set INGEST_EMBEDDED_WORKER=false and run `rag-worker` separately"
            ) from exc
        from src.services.ingestion.ocr import OcrEngines

        s = self.settings
        ocr = (
            OcrEngines(
                lambda name: self.registries.ocr_engines.create(name, s), s.ocr_engine, s.ocr_concurrency
            )
            if s.ocr_enabled
            else None
        )
        if ocr is not None:
            self._closers.append(ocr.close)
        return IngestionService(
            settings=s,
            config=self.config,
            parsers=self.parsers,
            make_chunker=lambda spec: self.registries.chunkers.create(spec.name, spec),
            split_table=split_table,
            models=self.models,
            writer=self.vectors.writer,
            registry=self.vectors.registry,
            ocr=ocr,
            keywords=KeywordExtractor(s.keyword_top_k),
            lock=self.jobs.lock,
            on_change=self.corpus.bump,
        )

    # --- lifecycle -------------------------------------------------------------------------
    async def start(self) -> None:
        specs: list[IndexSpec] = [IndexSpec(self.settings.es_index_registry, None)]
        for collection in self.config.collections.values():
            dims = self.models.embedder(collection.embedding_model).dimensions
            specs += [
                IndexSpec(
                    name,
                    dims,
                    shards=collection.shards,
                    replicas=collection.replicas,
                    vector_index_type=collection.vector_index_type,
                )
                for name in collection.index_names().values()
            ]
        await self.vectors.start()
        await self.vectors.writer.ensure_indices(specs)
        await self.jobs.start()
        if self.role in ("api", "mcp"):  # serving processes fail fast; the others load it only if used
            await self.reranker.start()

    async def start_watchers(self) -> None:
        if not (self.settings.watch_data_dir and self.ingestion):
            return
        from src.services.ingestion.watcher import DataDirectoryWatcher

        extensions = self.parsers.extensions
        for name, collection in self.config.collections.items():

            async def submit(path, _name=name) -> None:
                await self.jobs.submit(JobSpec(collection=_name, path=str(path)))

            watcher = DataDirectoryWatcher(
                self.store.directory(collection), extensions, submit, self.settings.watch_debounce_seconds
            )
            await watcher.start()
            self.watchers.append(watcher)

    async def handle_job(self, spec: JobSpec) -> dict:
        assert self.ingestion is not None, "this process was built without the ingestion stack"
        # Jobs arrive through a shared queue: whoever can write to it must not be able to make a worker
        # read arbitrary files. (Direct CLI ingestion does not go through here and may use any path.)
        if not await asyncio.to_thread(self.store.within_data_dir, Path(spec.path)):
            raise InvalidRequestError(f"refusing to ingest a path outside the data directory: {spec.path}")
        return (await self.ingestion.ingest(spec)).to_dict()

    def start_embedded_worker(self, stop: asyncio.Event) -> asyncio.Task[None]:
        return asyncio.create_task(
            self.jobs.run_worker(self.handle_job, concurrency=self.settings.ingest_concurrency, stop=stop)
        )

    async def readiness(self) -> dict[str, str]:
        """Per-dependency status, ``"ok"`` or the error text. Never raises."""
        checks: dict[str, Callable[[], Awaitable[None]]] = {
            "vector_store": self.vectors.ping,
            "cache": self.cache.ping,
            "conversations": self.conversations.ping,
            "jobs": self.jobs.ping,
        }
        if self.rate_limiter:
            checks["rate_limiter"] = self.rate_limiter.ping
        report: dict[str, str] = {}
        for name, check in checks.items():
            try:
                await check()
                report[name] = "ok"
            except Exception as exc:
                report[name] = f"{type(exc).__name__}: {exc}"
        return report

    async def close(self) -> None:
        for watcher in self.watchers:
            await watcher.stop()
        for close in reversed(self._closers):
            try:
                await close()
            except Exception as exc:
                logger.error("error while closing: %s", exc)
