"""The LLM providers this system can talk to, and which models an API key gives access to.

Most providers speak the OpenAI protocol, so one row here is all it takes to add another: name, endpoint
and the setting that holds its key. The rest (Anthropic, Google, Azure OpenAI, Ollama) have a factory of their
own in :mod:`src.adapters.models.providers`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import httpx

from src.core.errors import InvalidRequestError, ModelAccessError, ModelError, NotFoundError

if TYPE_CHECKING:
    from src.core.config import Settings

Protocol = Literal["openai", "azure_openai", "anthropic", "google", "ollama"]
ModelKind = Literal["chat", "embedding", "other"]


@dataclass(frozen=True, slots=True)
class Provider:
    name: str
    label: str
    protocol: Protocol
    #: Default endpoint; a profile's ``base_url`` overrides it.
    base_url: str = ""
    #: The ``Settings`` field (and environment variable) holding the key; "" when none is needed.
    key_field: str = ""
    embeddings: bool = False
    #: Path that validates the key, for a provider whose model list is public.
    key_check: str = ""

    @property
    def key_variable(self) -> str | None:
        return self.key_field.upper() or None


PROVIDERS: dict[str, Provider] = {
    p.name: p
    for p in (
        Provider("openai", "OpenAI", "openai", "https://api.openai.com/v1", "openai_api_key", True),
        Provider("anthropic", "Anthropic", "anthropic", "https://api.anthropic.com", "anthropic_api_key"),
        Provider(
            "google",
            "Google Gemini",
            "google",
            "https://generativelanguage.googleapis.com",
            "google_api_key",
            True,
        ),
        Provider("azure_openai", "Azure OpenAI", "azure_openai", "", "azure_openai_api_key", True),
        Provider("groq", "Groq", "openai", "https://api.groq.com/openai/v1", "groq_api_key"),
        Provider("mistral", "Mistral AI", "openai", "https://api.mistral.ai/v1", "mistral_api_key", True),
        Provider("deepseek", "DeepSeek", "openai", "https://api.deepseek.com/v1", "deepseek_api_key"),
        Provider("xai", "xAI", "openai", "https://api.x.ai/v1", "xai_api_key"),
        Provider(
            "together", "Together AI", "openai", "https://api.together.xyz/v1", "together_api_key", True
        ),
        Provider(
            "openrouter",
            "OpenRouter",
            "openai",
            "https://openrouter.ai/api/v1",
            "openrouter_api_key",
            True,
            "/key",
        ),
        Provider(
            "fireworks",
            "Fireworks AI",
            "openai",
            "https://api.fireworks.ai/inference/v1",
            "fireworks_api_key",
            True,
        ),
        Provider("ollama", "Ollama (local)", "ollama", "http://localhost:11434", "", True),
    )
}

#: Parts of model ids that are neither chat nor embedding models. Providers rarely say what a model is for.
_OTHER = (
    "whisper", "tts", "dall-e", "image", "moderation", "realtime", "audio", "transcribe", "sora", "rerank",
    "guard", "flux", "stable-diffusion", "video", "ocr", "speech", "imagen", "veo", "davinci", "babbage",
)  # fmt: skip


#: Google and xAI answer 400 to a malformed key.
_REFUSED = (400, 401, 403)


@dataclass(frozen=True, slots=True)
class AvailableModel:
    provider: str
    id: str
    kind: ModelKind

    @property
    def ref(self) -> str:
        return f"{self.provider}/{self.id}"


def get_provider(name: str) -> Provider:
    try:
        return PROVIDERS[name]
    except KeyError:
        raise NotFoundError(f"unknown provider '{name}'. Available: {', '.join(sorted(PROVIDERS))}") from None


def configured_key(provider: Provider, settings: Settings) -> str:
    secret = getattr(settings, provider.key_field) if provider.key_field else None
    return secret.get_secret_value() if secret else ""


def is_configured(provider: Provider, settings: Settings) -> bool:
    if provider.protocol == "ollama":
        return settings.ollama_base_url is not None
    return bool(configured_key(provider, settings))


def endpoint(provider: Provider, settings: Settings) -> str:
    if provider.name == "openai" and settings.openai_base_url:
        return settings.openai_base_url.rstrip("/")
    if provider.protocol == "ollama" and settings.ollama_base_url:
        return settings.ollama_base_url.rstrip("/")
    return provider.base_url


def _kind(model_id: str, entry: dict[str, Any]) -> ModelKind:
    lowered = model_id.lower()
    stated = str(entry.get("type") or "")  # Together states it
    methods = entry.get("supportedGenerationMethods")  # Google states it
    if "embed" in lowered or stated == "embedding":
        return "embedding"
    if any(part in lowered for part in _OTHER) or (
        stated and stated not in ("chat", "language", "code", "model")
    ):
        return "other"
    if methods is not None and "generateContent" not in methods:
        return "other"
    return "chat"


async def list_models(
    name: str,
    settings: Settings,
    api_key: str | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[AvailableModel]:
    """Ask the provider which models ``api_key`` (default: the server's key) may use.

    The key goes to the provider's own endpoint and nowhere else; callers cannot choose the endpoint.
    """
    provider = get_provider(name)
    if provider.protocol == "azure_openai":
        raise InvalidRequestError(
            "Azure OpenAI does not list deployments for an API key: declare them as chat_models in RAG_CONFIG"
        )
    key = api_key or configured_key(provider, settings)
    if provider.key_field and not key:
        raise InvalidRequestError(
            f"no API key for {provider.label}: send `api_key` or set {provider.key_variable}"
        )
    base, headers, params = endpoint(provider, settings), {}, {}
    if provider.protocol == "anthropic":
        url, params = f"{base}/v1/models", {"limit": "1000"}
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    elif provider.protocol == "google":
        url, params, headers = f"{base}/v1beta/models", {"pageSize": "1000"}, {"x-goog-api-key": key}
    elif provider.protocol == "ollama":
        url = f"{base}/api/tags"
    else:
        url, headers = f"{base}/models", {"Authorization": f"Bearer {key}"}
    try:
        async with httpx.AsyncClient(timeout=settings.model_timeout_seconds, transport=transport) as client:
            if provider.key_check:
                response = await client.get(f"{base}{provider.key_check}", headers=headers)
                if response.status_code in _REFUSED:
                    raise ModelAccessError(f"{provider.label} did not accept the API key")
            response = await client.get(url, headers=headers, params=params)
    except httpx.HTTPError as exc:
        raise ModelError(f"{provider.label}: listing models failed: {type(exc).__name__}") from exc
    if response.status_code in _REFUSED:
        raise ModelAccessError(f"{provider.label} did not accept the API key")
    if response.status_code != 200:
        raise ModelError(f"{provider.label}: listing models failed with HTTP {response.status_code}")
    try:
        body = response.json()
        entries = body if isinstance(body, list) else body.get("data") or body.get("models") or []
        ids = {str(e.get("id") or e["name"]).removeprefix("models/"): e for e in entries}
    except (ValueError, KeyError, AttributeError) as exc:
        raise ModelError(f"{provider.label}: unexpected answer when listing models") from exc
    return [AvailableModel(provider.name, i, _kind(i, e)) for i, e in sorted(ids.items())]
