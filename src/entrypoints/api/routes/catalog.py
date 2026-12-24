from __future__ import annotations

from fastapi import APIRouter, Query

from src.contracts.models import (
    CollectionInfo,
    DeleteResponse,
    DocumentList,
    ModelsResponse,
    OptionsResponse,
    ProviderInfo,
    ProviderModelsRequest,
    ProviderModelsResponse,
    ToolServerInfo,
)
from src.entrypoints.api.deps import RateLimited, ServiceDep

router = APIRouter(prefix="/api/v1", tags=["catalog"])


@router.get("/collections", response_model=list[CollectionInfo])
async def list_collections(service: ServiceDep):
    return await service.collections()


@router.get("/models", response_model=ModelsResponse)
async def list_models(service: ServiceDep):
    return await service.models()


@router.get("/options", response_model=OptionsResponse)
async def list_options(service: ServiceDep):
    """Every strategy, provider, engine and style that can be selected in this deployment."""
    return await service.options()


@router.get("/providers", response_model=list[ProviderInfo])
async def list_providers(service: ServiceDep):
    return await service.providers()


@router.post(
    "/providers/{provider}/models", response_model=ProviderModelsResponse, dependencies=[RateLimited]
)
async def list_provider_models(
    service: ServiceDep, provider: str, payload: ProviderModelsRequest | None = None
):
    """The models an API key may use. Pass a model's ``ref`` as ``model`` to /ask or /chat."""
    key = payload.api_key.get_secret_value() if payload and payload.api_key else None
    return await service.provider_models(provider, key)


@router.get("/tools", response_model=list[ToolServerInfo])
async def list_tools(service: ServiceDep):
    """The connected MCP servers and the tools the chat model may call."""
    return await service.tools()


@router.get("/documents", response_model=DocumentList)
async def list_documents(
    service: ServiceDep,
    collection: str | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Documents fully ingested into a collection (from the ingestion ledger)."""
    return await service.documents(collection, limit=limit, offset=offset)


@router.delete("/documents", response_model=DeleteResponse, dependencies=[RateLimited])
async def delete_documents(service: ServiceDep, source: str, collection: str | None = None):
    """Remove every chunk of one document (by its source path) from a collection."""
    return await service.delete_document(source, collection)
