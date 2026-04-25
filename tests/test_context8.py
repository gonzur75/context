from fastapi.testclient import TestClient

from context8 import main
from context8.app import app, get_greeting_provider


def test_main_prints_greeting(capsys) -> None:
    main()

    assert capsys.readouterr().out == "Hello from context8!\n"


def test_greeting_endpoint_uses_default_dependency() -> None:
    response = TestClient(app).get("/greeting")

    assert response.status_code == 200
    assert response.json() == {"message": "Hello from context8!"}


def test_greeting_endpoint_uses_overridden_dependency() -> None:
    class TestGreetingProvider:
        def greeting(self) -> str:
            return "Hello from test provider!"

    def override_greeting_provider() -> TestGreetingProvider:
        return TestGreetingProvider()

    app.dependency_overrides[get_greeting_provider] = override_greeting_provider
    try:
        response = TestClient(app).get("/greeting")
    finally:
        app.dependency_overrides = {}

    assert response.status_code == 200
    assert response.json() == {"message": "Hello from test provider!"}
