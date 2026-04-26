"""Small authentication helpers for internal APIs."""

from fastapi import HTTPException, status
from pydantic import SecretStr


def verify_api_key(provided: str | None, expected: SecretStr | str | None) -> None:
    """Validate an API key if one is configured.

    Args:
        provided: API key from the request.
        expected: Configured expected API key.

    Raises:
        HTTPException: If the key is required and invalid.
    """
    expected_value = expected.get_secret_value() if isinstance(expected, SecretStr) else expected
    if expected_value and provided != expected_value:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )
