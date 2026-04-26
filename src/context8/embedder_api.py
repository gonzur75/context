"""FastAPI application exposing embedding and re-ranking endpoints."""

from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, Header

from context8.config import Settings, get_settings
from context8.embeddings import HashEmbeddingService, rerank_candidates
from context8.models import EmbedRequest, EmbedResponse, RerankRequest, RerankResponse
from context8.security import verify_api_key


def create_app() -> FastAPI:
    """Create the embedder FastAPI application.

    Returns:
        Configured FastAPI app.
    """
    app = FastAPI(title="Context8 Embedder", version="0.1.0")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Return service health."""
        return {"status": "ok"}

    @app.post("/embed", response_model=EmbedResponse)
    async def embed(
        request: EmbedRequest,
        settings: Annotated[Settings, Depends(get_settings)],
        api_key: Annotated[str | None, Header(alias="api-key")] = None,
    ) -> EmbedResponse:
        """Embed request texts."""
        verify_api_key(api_key, settings.embedder_api_key)
        service = HashEmbeddingService(dimensions=settings.embedding_dimensions)
        vectors = service.embed_texts(request.texts)
        return EmbedResponse(dimensions=service.dimensions, vectors=vectors)

    @app.post("/rerank", response_model=RerankResponse)
    async def rerank(
        request: RerankRequest,
        settings: Annotated[Settings, Depends(get_settings)],
        api_key: Annotated[str | None, Header(alias="api-key")] = None,
    ) -> RerankResponse:
        """Re-rank candidate chunks."""
        verify_api_key(api_key, settings.embedder_api_key)
        return RerankResponse(results=rerank_candidates(request.query, request.candidates))

    return app


app = create_app()


def run() -> None:
    """Run the embedder API with Uvicorn."""
    uvicorn.run("context8.embedder_api:app", host="0.0.0.0", port=8500)  # noqa: S104
