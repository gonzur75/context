from collections.abc import Callable

import pytest

type PayloadFactory = Callable[..., dict[str, object]]


@pytest.fixture
def document_chunk_payload() -> PayloadFactory:
    def build_payload(**overrides: object) -> dict[str, object]:
        payload: dict[str, object] = {
            "id": "chunk-1",
            "package": "fastapi",
            "source_url": "https://fastapi.tiangolo.com/tutorial/dependencies/",
            "text": "FastAPI dependency injection example.",
            "ordinal": 0,
        }
        payload.update(overrides)
        return payload

    return build_payload


@pytest.fixture
def search_candidate_payload() -> PayloadFactory:
    def build_payload(**overrides: object) -> dict[str, object]:
        payload: dict[str, object] = {
            "id": "chunk-1",
            "text": "Dependency injection",
            "score": 0.98,
            "package": "fastapi",
            "version": "latest",
            "source_url": "https://fastapi.tiangolo.com/tutorial/dependencies/",
            "ordinal": 0,
        }
        payload.update(overrides)
        return payload

    return build_payload
