"""Qdrant persistence for Context8 chunks."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Protocol

from qdrant_client import QdrantClient
from qdrant_client import models as qmodels

from context8.models import Metadata, SearchCandidate

if TYPE_CHECKING:
    from collections.abc import Sequence

    from context8.config import Settings
    from context8.models import DocumentChunk

_COLLECTION_SAFE_RE = re.compile(r"[^a-zA-Z0-9_-]+")


class DocumentStore(Protocol):
    """Persistence boundary for document chunks."""

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[Sequence[float]],
    ) -> str:
        """Store chunks and vectors.

        Args:
            chunks: Chunks to store.
            vectors: Dense vectors aligned with chunks.

        Returns:
            Collection name.
        """

    def search(
        self,
        *,
        package: str,
        version: str,
        vector: Sequence[float],
        limit: int,
    ) -> list[SearchCandidate]:
        """Search for nearest chunks.

        Args:
            package: Package name.
            version: Package version.
            vector: Query vector.
            limit: Maximum candidate count.

        Returns:
            Candidate chunks.
        """


class QdrantDocumentStore:
    """DocumentStore backed by Qdrant collections."""

    def __init__(self, settings: Settings) -> None:
        """Initialize the Qdrant client.

        Args:
            settings: Application settings.
        """
        self._settings = settings
        qdrant_api_key = settings.qdrant_api_key
        self._client = QdrantClient(
            url=str(settings.qdrant_url),
            api_key=qdrant_api_key.get_secret_value() if qdrant_api_key else None,
            timeout=settings.qdrant_timeout_seconds,
        )

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[Sequence[float]],
    ) -> str:
        """Store chunks in a package/version collection."""
        if len(chunks) != len(vectors):
            msg = "chunks and vectors must have the same length"
            raise ValueError(msg)
        if not chunks:
            msg = "at least one chunk is required"
            raise ValueError(msg)

        vector_size = len(vectors[0])
        collection = collection_name(
            prefix=self._settings.collection_prefix,
            package=chunks[0].package,
            version=chunks[0].version,
        )
        self.ensure_collection(collection, vector_size)
        self.delete_source(collection, str(chunks[0].source_url))

        points = [
            qmodels.PointStruct(
                id=chunk.id,
                vector=list(vector),
                payload=_chunk_payload(chunk),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(collection_name=collection, points=points)
        return collection

    def delete_source(self, collection: str, source_url: str) -> None:
        """Delete existing chunks for one source URL.

        Args:
            collection: Collection name.
            source_url: Source URL or local path to replace.
        """
        self._client.delete(
            collection_name=collection,
            points_selector=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="source_url",
                        match=qmodels.MatchValue(value=source_url),
                    )
                ]
            ),
        )

    def search(
        self,
        *,
        package: str,
        version: str,
        vector: Sequence[float],
        limit: int,
    ) -> list[SearchCandidate]:
        """Search Qdrant for nearest chunks."""
        collection = collection_name(self._settings.collection_prefix, package, version)
        if not self._client.collection_exists(collection_name=collection):
            return []

        response = self._client.query_points(
            collection_name=collection,
            query=list(vector),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [_candidate_from_point(point) for point in response.points]

    def ensure_collection(self, collection: str, vector_size: int) -> None:
        """Create a collection if it does not already exist.

        Args:
            collection: Collection name.
            vector_size: Dense vector size.
        """
        if self._client.collection_exists(collection_name=collection):
            return
        self._client.create_collection(
            collection_name=collection,
            vectors_config=qmodels.VectorParams(size=vector_size, distance=qmodels.Distance.COSINE),
        )


def collection_name(prefix: str, package: str, version: str) -> str:
    """Build a Qdrant-safe collection name.

    Args:
        prefix: Collection prefix.
        package: Package name.
        version: Version label.

    Returns:
        Sanitized collection name.
    """
    raw = f"{prefix}_{package}_{version}".lower()
    return _COLLECTION_SAFE_RE.sub("_", raw).strip("_")


def _chunk_payload(chunk: DocumentChunk) -> dict[str, object]:
    """Build Qdrant payload for one chunk."""
    return {
        "package": chunk.package,
        "version": chunk.version,
        "source_url": str(chunk.source_url),
        "title": chunk.title,
        "text": chunk.text,
        "ordinal": chunk.ordinal,
        "metadata": chunk.metadata,
    }


def _candidate_from_point(point: qmodels.ScoredPoint) -> SearchCandidate:
    """Convert a Qdrant point into a search candidate."""
    payload = point.payload or {}
    metadata = payload.get("metadata")
    return SearchCandidate.model_validate(
        {
            "id": str(point.id),
            "text": _payload_str(payload, "text"),
            "score": float(point.score),
            "package": _payload_str(payload, "package"),
            "version": _payload_str(payload, "version"),
            "source_url": _payload_str(payload, "source_url"),
            "title": _payload_optional_str(payload, "title"),
            "ordinal": _payload_int(payload, "ordinal"),
            "metadata": _clean_metadata(metadata if isinstance(metadata, dict) else {}),
        }
    )


def _payload_str(payload: dict[str, object], key: str) -> str:
    """Read a string payload value."""
    value = payload.get(key)
    return value if isinstance(value, str) else ""


def _payload_optional_str(payload: dict[str, object], key: str) -> str | None:
    """Read an optional string payload value."""
    value = payload.get(key)
    return value if isinstance(value, str) else None


def _payload_int(payload: dict[str, object], key: str) -> int:
    """Read an int payload value."""
    value = payload.get(key)
    return value if isinstance(value, int) else 0


def _clean_metadata(raw: dict[object, object]) -> Metadata:
    """Keep only scalar metadata values."""
    metadata: Metadata = {}
    for key, value in raw.items():
        if isinstance(key, str) and isinstance(value, str | int | float | bool):
            metadata[key] = value
    return metadata
