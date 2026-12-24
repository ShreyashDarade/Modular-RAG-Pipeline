"""Resolve named model profiles to ready-to-use ports.

Profiles are validated and built *once, at start-up* (``build_all``): a bad provider name, a
missing API key or a missing optional package stops the process immediately instead of
failing on the first request that happens to use that model.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict

from pydantic import SecretStr

from src.adapters.models.catalog import AvailableModel, get_provider, is_configured, list_models
from src.adapters.models.langchain_models import CachingEmbedder
from src.core.config import Settings
from src.core.errors import InvalidRequestError, NotFoundError
from src.core.specs import ChatModelSpec, EmbeddingModelSpec, RagConfig
from src.ports.models import ChatModel, Embedder
from src.ports.registry import Registries
from src.ports.runtime import Cache


def _identity(spec: EmbeddingModelSpec) -> str:
    """Everything a vector depends on. Provider options matter (prefixes, pooling, revision...)."""
    options = hashlib.sha256(json.dumps(spec.options, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return f"{spec.provider}/{spec.model}/{spec.base_url or ''}/{options}"


#: Clients kept for models that requests named themselves (``provider/model``), least recently used first out.
MAX_DYNAMIC_MODELS = 64


class ModelRegistry:
    def __init__(
        self,
        config: RagConfig,
        settings: Settings,
        registries: Registries,
        *,
        query_cache: Cache | None = None,
    ) -> None:
        self._chat: dict[str, ChatModel] = {}
        self._embedders: dict[str, Embedder] = {}
        self._dynamic: OrderedDict[str, ChatModel] = OrderedDict()
        self._registries = registries
        self._settings = settings
        self.default_chat = config.default_chat_model
        for name, chat_spec in config.chat_models.items():
            self._chat[name] = registries.chat_providers.create(chat_spec.provider, name, chat_spec, settings)
        for name, embedding_spec in config.embedding_models.items():
            inner = registries.embedding_providers.create(
                embedding_spec.provider, name, embedding_spec, settings
            )
            self._embedders[name] = CachingEmbedder(
                inner,
                max_entries=settings.embedding_cache_entries,
                shared=query_cache,
                shared_ttl=settings.cache_ttl_seconds,
                identity=_identity(embedding_spec),
            )

    def chat(self, name: str | None = None, api_key: str | None = None) -> ChatModel:
        """A configured profile by name, or any ``provider/model`` - with the caller's ``api_key`` if given,
        else with the server's key for that provider."""
        key = name or self.default_chat
        if key in self._chat:
            if api_key:
                raise InvalidRequestError("`api_key` goes with `model` written as `provider/model`")
            return self._chat[key]
        provider, slash, model = key.partition("/")
        if slash and model and self._settings.dynamic_models_enabled:
            return self._dynamic_chat(provider, model, api_key)
        raise NotFoundError(
            f"unknown chat model '{key}'. Available: {', '.join(sorted(self._chat))}"
            + (", or any `provider/model`" if self._settings.dynamic_models_enabled else "")
        )

    def _dynamic_chat(self, provider: str, model: str, api_key: str | None) -> ChatModel:
        info = get_provider(provider)
        if not api_key and not is_configured(info, self._settings):
            raise InvalidRequestError(
                f"no API key for {info.label}: send `api_key` or set {info.key_variable}"
            )
        ref = f"{provider}/{model}"
        # the key is part of the identity (hashed): one caller's client is never used for another caller
        cache_key = f"{ref}:{hashlib.sha256((api_key or '').encode()).hexdigest()}"
        chat = self._dynamic.get(cache_key)
        if chat is None:
            settings = self._settings
            if api_key and info.key_field:
                settings = settings.model_copy(update={info.key_field: SecretStr(api_key)})
            # no temperature or token limit: which of them a model accepts is not known here
            chat = self._registries.chat_providers.create(
                provider, ref, ChatModelSpec(provider=provider, model=model), settings
            )
            self._dynamic[cache_key] = chat
            while len(self._dynamic) > MAX_DYNAMIC_MODELS:
                self._dynamic.popitem(last=False)
        self._dynamic.move_to_end(cache_key)
        return chat

    async def available(self, provider: str, api_key: str | None = None) -> list[AvailableModel]:
        """The models ``provider`` offers to ``api_key`` (default: the server's key)."""
        return await list_models(provider, self._settings, api_key)

    def embedder(self, name: str) -> Embedder:
        try:
            return self._embedders[name]
        except KeyError:
            raise NotFoundError(
                f"unknown embedding model '{name}'. Available: {', '.join(sorted(self._embedders))}"
            ) from None

    def chat_names(self) -> list[str]:
        return sorted(self._chat)

    def embedding_names(self) -> list[str]:
        return sorted(self._embedders)
