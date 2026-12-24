"""Use cases. :class:`RagService` is the one place a use case is implemented; HTTP routes are
thin adapters over it."""

from src.application.service import IngestOutcome, RagService

__all__ = ["IngestOutcome", "RagService"]
