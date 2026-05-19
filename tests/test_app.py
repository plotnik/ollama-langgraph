from contextlib import asynccontextmanager

from fastapi.testclient import TestClient

from app.config import Settings
from app.graph import build_chat_graph
from app.main import app
from app.memory import InMemoryChatStore
from app.models import TokenUsage


class FakeOllamaClient:
    model = "fake-model"

    async def chat(self, messages):
        response = f"received {messages[-1].content}"
        return (
            response,
            TokenUsage(prompt_tokens=10, completion_tokens=3, total_tokens=13),
            {"message": {"content": response}},
        )


@asynccontextmanager
async def fake_lifespan(app):
    settings = Settings(
        ollama_base_url="http://testserver:11434",
        ollama_model="fake-model",
        chat_system_prompt="System test prompt.",
        memory_max_messages=10,
    )
    store = InMemoryChatStore(max_messages=settings.memory_max_messages)
    ollama = FakeOllamaClient()
    app.state.settings = settings
    app.state.store = store
    app.state.ollama = ollama
    app.state.chat_graph = build_chat_graph(settings, store, ollama)
    yield


def test_chat_records_memory_metrics_and_prompt_trace():
    app.router.lifespan_context = fake_lifespan
    with TestClient(app) as client:
        response = client.post(
            "/chat",
            json={
                "session_id": "abc",
                "message": "hello",
                "include_prompt_trace": True,
            },
        )

        assert response.status_code == 200
        payload = response.json()
        assert payload["response"] == "received hello"
        assert payload["token_usage"]["total_tokens"] == 13
        assert payload["response_time_ms"] >= 0
        assert payload["prompt_messages"] == [
            {"role": "system", "content": "System test prompt."},
            {"role": "user", "content": "hello"},
        ]

        history = client.get("/sessions/abc/history").json()
        assert history["messages"] == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "received hello"},
        ]

        traces = client.get("/sessions/abc/traces").json()
        assert len(traces) == 1
        assert traces[0]["prompt_messages"] == payload["prompt_messages"]


def test_openapi_schema_is_available():
    app.router.lifespan_context = fake_lifespan
    with TestClient(app) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert "/chat" in schema["paths"]
