from typing import Annotated, Protocol

from fastapi import Depends, FastAPI


class GreetingProvider(Protocol):
    def greeting(self) -> str: ...


class StaticGreetingProvider:
    def greeting(self) -> str:
        return "Hello from context8!"


def get_greeting_provider() -> GreetingProvider:
    return StaticGreetingProvider()


GreetingDependency = Annotated[GreetingProvider, Depends(get_greeting_provider)]

app = FastAPI()


@app.get("/greeting")
def read_greeting(greeting_provider: GreetingDependency) -> dict[str, str]:
    return {"message": greeting_provider.greeting()}
