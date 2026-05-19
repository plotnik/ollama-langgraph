from datetime import UTC, datetime
from time import perf_counter
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, StateGraph

from app.config import Settings
from app.memory import InMemoryChatStore
from app.models import ChatMessage, PromptTrace, TokenUsage
from app.ollama_client import OllamaChatClient


class ChatState(TypedDict, total=False):
    session_id: str
    user_message: str
    history: list[ChatMessage]
    prompt_messages: list[ChatMessage]
    response: str
    response_time_ms: float
    token_usage: TokenUsage
    trace_id: str
    created_at: str
    raw_ollama_response: dict


def build_chat_graph(
    settings: Settings,
    store: InMemoryChatStore,
    ollama: OllamaChatClient,
):
    async def load_memory(state: ChatState) -> ChatState:
        return {
            **state,
            "history": store.get_messages(state["session_id"]),
        }

    async def build_prompt(state: ChatState) -> ChatState:
        prompt_messages = [
            ChatMessage(role="system", content=settings.chat_system_prompt),
            *state.get("history", []),
            ChatMessage(role="user", content=state["user_message"]),
        ]
        return {
            **state,
            "prompt_messages": prompt_messages,
            "trace_id": str(uuid4()),
            "created_at": datetime.now(UTC).isoformat(),
        }

    async def call_llm(state: ChatState) -> ChatState:
        started = perf_counter()
        response, token_usage, raw_response = await ollama.chat(state["prompt_messages"])
        elapsed_ms = (perf_counter() - started) * 1000
        return {
            **state,
            "response": response,
            "response_time_ms": round(elapsed_ms, 2),
            "token_usage": token_usage,
            "raw_ollama_response": raw_response,
        }

    async def save_memory_and_trace(state: ChatState) -> ChatState:
        store.append_exchange(
            state["session_id"],
            state["user_message"],
            state["response"],
        )
        store.append_trace(
            state["session_id"],
            PromptTrace(
                trace_id=state["trace_id"],
                session_id=state["session_id"],
                model=ollama.model,
                created_at=state["created_at"],
                response_time_ms=state["response_time_ms"],
                token_usage=state["token_usage"],
                prompt_messages=state["prompt_messages"],
                response=state["response"],
            ),
        )
        return state

    graph = StateGraph(ChatState)
    graph.add_node("load_memory", load_memory)
    graph.add_node("build_prompt", build_prompt)
    graph.add_node("call_llm", call_llm)
    graph.add_node("save_memory_and_trace", save_memory_and_trace)
    graph.set_entry_point("load_memory")
    graph.add_edge("load_memory", "build_prompt")
    graph.add_edge("build_prompt", "call_llm")
    graph.add_edge("call_llm", "save_memory_and_trace")
    graph.add_edge("save_memory_and_trace", END)
    return graph.compile()
