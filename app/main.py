from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, status

from app.config import Settings, get_settings
from app.graph import build_chat_graph
from app.memory import InMemoryChatStore
from app.models import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    PromptTrace,
    SessionHistory,
)
from app.ollama_client import OllamaChatClient


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    store = InMemoryChatStore(max_messages=settings.memory_max_messages)
    ollama = OllamaChatClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )
    app.state.settings = settings
    app.state.store = store
    app.state.ollama = ollama
    app.state.chat_graph = build_chat_graph(settings, store, ollama)
    yield


app = FastAPI(
    title="LangGraph Ollama Chat API",
    description=(
        "Chat API backed by Ollama and LangGraph. It keeps per-session memory, "
        "records response time, token usage, and exact prompt traces."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


def get_store() -> InMemoryChatStore:
    return app.state.store


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        ollama_base_url=settings.ollama_base_url,
        model=settings.ollama_model,
    )


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        result = await app.state.chat_graph.ainvoke(
            {
                "session_id": request.session_id,
                "user_message": request.message,
            }
        )
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not reach Ollama: {exc}",
        ) from exc

    prompt_messages = result["prompt_messages"] if request.include_prompt_trace else None
    return ChatResponse(
        session_id=request.session_id,
        response=result["response"],
        model=app.state.ollama.model,
        response_time_ms=result["response_time_ms"],
        token_usage=result["token_usage"],
        prompt_trace_id=result["trace_id"],
        prompt_messages=prompt_messages,
    )


@app.get(
    "/sessions/{session_id}/history",
    response_model=SessionHistory,
    tags=["sessions"],
)
async def get_history(
    session_id: str,
    store: InMemoryChatStore = Depends(get_store),
) -> SessionHistory:
    return SessionHistory(session_id=session_id, messages=store.get_messages(session_id))


@app.get(
    "/sessions/{session_id}/traces",
    response_model=list[PromptTrace],
    tags=["sessions"],
)
async def get_prompt_traces(
    session_id: str,
    store: InMemoryChatStore = Depends(get_store),
) -> list[PromptTrace]:
    return store.get_traces(session_id)


@app.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["sessions"],
)
async def clear_session(
    session_id: str,
    store: InMemoryChatStore = Depends(get_store),
) -> None:
    store.clear_session(session_id)
