import pytest
from pydantic import ValidationError

from context8.models import (
    DocumentChunk,
    EmbedRequest,
    EmbedResponse,
    IngestReport,
    RerankRequest,
    RerankResponse,
    SearchCandidate,
    SearchResponse,
)

pytestmark = pytest.mark.unit


def test_document_chunk_strips_strings_and_validates_url(document_chunk_payload) -> None:
    chunk = DocumentChunk.model_validate(
        document_chunk_payload(
            id="  chunk-1  ",
            package="  fastapi  ",
            title="  Dependencies  ",
            text="  Depends wires providers into endpoints.  ",
        )
    )

    assert chunk.id == "chunk-1"
    assert chunk.package == "fastapi"
    assert chunk.version == "latest"
    assert chunk.title == "Dependencies"
    assert chunk.text == "Depends wires providers into endpoints."
    assert str(chunk.source_url) == "https://fastapi.tiangolo.com/tutorial/dependencies/"


@pytest.mark.parametrize(
    "overrides",
    [
        {"extra_field": "nope"},
        {"text": "   "},
        {"source_url": "not a url"},
        {"ordinal": "0"},
        {"ordinal": -1},
    ],
)
def test_document_chunk_rejects_invalid_payloads(
    document_chunk_payload,
    overrides: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        DocumentChunk.model_validate(document_chunk_payload(**overrides))


def test_document_chunk_metadata_accepts_nested_values_and_serializes_to_json(
    document_chunk_payload,
) -> None:
    chunk = DocumentChunk.model_validate(
        document_chunk_payload(metadata={"section": "DI", "tags": ["fastapi", {"kind": "docs"}]})
    )

    assert chunk.model_dump(mode="json")["metadata"] == {
        "section": "DI",
        "tags": ["fastapi", {"kind": "docs"}],
    }


def test_embed_request_rejects_empty_text_list() -> None:
    with pytest.raises(ValidationError):
        EmbedRequest.model_validate({"texts": []})


def test_embed_request_accepts_non_empty_text_list() -> None:
    request = EmbedRequest.model_validate({"texts": ["first", "second"]})

    assert request.texts == ["first", "second"]


def test_embed_response_validates_vector_dimensions() -> None:
    response = EmbedResponse.model_validate({"dimensions": 2, "vectors": [[0.1, 0.2], [0.3, 0.4]]})

    assert response.model_dump() == {"dimensions": 2, "vectors": [[0.1, 0.2], [0.3, 0.4]]}


def test_embed_response_rejects_mismatched_vector_dimensions() -> None:
    with pytest.raises(ValidationError, match="declared dimensions"):
        EmbedResponse.model_validate({"dimensions": 2, "vectors": [[0.1]]})


def test_search_candidate_uses_ordinal_and_rejects_legacy_typo(search_candidate_payload) -> None:
    candidate = SearchCandidate.model_validate(search_candidate_payload())

    assert candidate.ordinal == 0
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        SearchCandidate.model_validate(search_candidate_payload(orginal=0, ordinal=None))


def test_rerank_request_requires_query_and_candidates(search_candidate_payload) -> None:
    candidate = SearchCandidate.model_validate(search_candidate_payload())
    request = RerankRequest.model_validate(
        {
            "query": "Depends",
            "candidates": [candidate.model_dump()],
        }
    )

    assert request.query == "Depends"
    assert request.candidates == [candidate]

    with pytest.raises(ValidationError):
        RerankRequest.model_validate({"query": "Depends", "candidates": []})


def test_rerank_response_uses_results_and_rejects_legacy_typo(search_candidate_payload) -> None:
    candidate = SearchCandidate.model_validate(search_candidate_payload())

    response = RerankResponse.model_validate({"results": [candidate.model_dump()]})

    assert response.results == [candidate]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RerankResponse.model_validate({"resutls": [candidate.model_dump()]})


def test_search_response_requires_non_empty_results() -> None:
    with pytest.raises(ValidationError):
        SearchResponse.model_validate(
            {
                "package": "fastapi",
                "version": "latest",
                "query": "Depends",
                "results": [],
            }
        )


def test_search_response_accepts_candidates(search_candidate_payload) -> None:
    candidate = SearchCandidate.model_validate(search_candidate_payload())
    response = SearchResponse.model_validate(
        {
            "package": "fastapi",
            "version": "latest",
            "query": "Depends",
            "results": [candidate.model_dump()],
        }
    )

    assert response.results == [candidate]


def test_ingest_report_rejects_negative_chunk_count() -> None:
    with pytest.raises(ValidationError):
        IngestReport.model_validate(
            {
                "package": "fastapi",
                "version": "latest",
                "source": "https://fastapi.tiangolo.com/",
                "chunks": -1,
                "collection": "docs",
            }
        )


def test_ingest_report_accepts_zero_chunks() -> None:
    report = IngestReport.model_validate(
        {
            "package": "fastapi",
            "version": "latest",
            "source": "https://fastapi.tiangolo.com/",
            "chunks": 0,
            "collection": "docs",
        }
    )

    assert report.chunks == 0
